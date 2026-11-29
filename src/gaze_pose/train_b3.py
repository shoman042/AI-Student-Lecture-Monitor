"""Module B with three states only: focused / head_down / looking_away (phone is handled by YOLO).
Compares two modes: raw (features as-is) and calib (each person's focusing baseline is subtracted).

Run from project root:   python -W ignore src/gaze_pose/train_b3.py

Outputs:
  reports/module_b3_official.csv    accuracy, F1, and recall on val and test (official split)
  reports/module_b3_confusion.csv   confusion matrices
  reports/module_b3_lopo.csv        leave-one-person-out across all subjects
  reports/module_b3_importance.csv  feature importances
  experiments/gaze_clf3.joblib        raw model for deployment (train+val, excluding p06)
  experiments/gaze_clf3_calib.joblib  calib model (requires a calibration stage in the pipeline)

Notes:
- roll was removed because its values are near +-180 (wrap) and not needed for the three states.
- Calibration here uses the median of focused images per person (oracle); in live use = 5 seconds of focus at the start of the session.
- The test set (p06) is not used for model/parameter selection. LOPO is for reporting, not tuning.
"""
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

LABELS = ["focused", "head_down", "looking_away"]
FEATS = ["face", "pitch", "abs_yaw", "iris_dev", "r_left", "r_right"]
BASE_COLS = ["pitch", "yaw", "r_left", "r_right"]
MODES = ["raw", "calib"]
Path("reports").mkdir(exist_ok=True); Path("experiments").mkdir(exist_ok=True)

df = pd.read_csv("data/features/features.csv")
df = df[df.label.isin(LABELS)].copy()                        # drop phone
base = df[(df.label == "focused") & (df.face == 1)].groupby("person")[BASE_COLS].median()
print("images per split/label (excluding phone):")
print(df.groupby(["split", "label"]).size().unstack().fillna(0).astype(int))

def prepare(d, mode):
    d = d.copy()
    if mode == "calib":
        for c in BASE_COLS:
            d[c] = d[c] - d["person"].map(base[c])
        d["iris_dev"] = (d["r_left"].abs() + d["r_right"].abs()) / 2
    else:
        d["iris_dev"] = ((d["r_left"] - 0.5).abs() + (d["r_right"] - 0.5).abs()) / 2
    d["abs_yaw"] = d["yaw"].abs()
    return d

data = {m: prepare(df, m) for m in MODES}

def make_rf():
    return RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")

def metrics(y, p):
    rec = recall_score(y, p, labels=LABELS, average=None, zero_division=0)
    return dict(accuracy=round(accuracy_score(y, p), 3),
                macro_f1=round(f1_score(y, p, average="macro", labels=LABELS), 3),
                **{f"recall_{l}": round(float(r), 2) for l, r in zip(LABELS, rec)})

def rule(r, pitch_th=-15, yaw_th=20, iris_th=0.15):
    if r["face"] == 0 or r["pitch"] < pitch_th: return "head_down"
    if r["abs_yaw"] > yaw_th or r["iris_dev"] > iris_th: return "looking_away"
    return "focused"

rows, cms, imps, lopo_all = [], [], [], []
for mode in MODES:
    d = data[mode]
    print(f"\n################ mode = {mode} ################")
    # 1) Official split
    tr = d[d.split == "train"]
    fill = tr[FEATS].median()
    clf = make_rf().fit(tr[FEATS].fillna(fill), tr.label)
    for split in ["val", "test"]:
        te = d[d.split == split]
        p = clf.predict(te[FEATS].fillna(fill))
        rows.append(dict(mode=mode, model="RF 3-class", split=split, n=len(te), **metrics(te.label, p)))
        cm = pd.DataFrame(confusion_matrix(te.label, p, labels=LABELS), index=LABELS, columns=LABELS)
        print(f"\n=== RF 3-class ({split}) ==="); print(rows[-1]); print(cm)
        cms.append(cm.assign(mode=mode, split=split).reset_index().rename(columns={"index": "true"}))
        pr = te.apply(rule, axis=1)
        rows.append(dict(mode=mode, model="Rule-based", split=split, n=len(te), **metrics(te.label, pr)))
        print("Rule-based:", rows[-1])
    imps.append(pd.Series(clf.feature_importances_, index=FEATS, name=mode))
    print("importance:", imps[-1].round(3).to_dict())

    # 2) Leave-One-Person-Out
    lopo = []
    for tr_i, te_i in LeaveOneGroupOut().split(d, groups=d.person):
        a, b = d.iloc[tr_i], d.iloc[te_i]
        f = a[FEATS].median()
        m = make_rf().fit(a[FEATS].fillna(f), a.label)
        lopo.append(dict(mode=mode, person=b.person.iloc[0], n=len(b),
                         **metrics(b.label, m.predict(b[FEATS].fillna(f)))))
    lopo = pd.DataFrame(lopo)
    lopo_all.append(lopo)
    print(f"\n=== LOPO ({mode}) ==="); print(lopo.set_index("person").drop(columns="mode"))
    print("mean:", lopo[["accuracy", "macro_f1"]].mean().round(3).to_dict(),
          " std macro_f1:", round(lopo.macro_f1.std(), 3))

    # 3) Deployment model: train + val (excluding p06)
    dep = d[d.split.isin(["train", "val"])]
    fd = dep[FEATS].median()
    final = make_rf().fit(dep[FEATS].fillna(fd), dep.label)
    out = "experiments/gaze_clf3.joblib" if mode == "raw" else "experiments/gaze_clf3_calib.joblib"
    joblib.dump((final, FEATS, fd), out)
    print("saved ->", out, "(classes:", list(final.classes_), ")")

pd.DataFrame(rows).to_csv("reports/module_b3_official.csv", index=False)
pd.concat(cms).to_csv("reports/module_b3_confusion.csv", index=False)
pd.concat(imps, axis=1).to_csv("reports/module_b3_importance.csv")
pd.concat(lopo_all).to_csv("reports/module_b3_lopo.csv", index=False)

print("\n================ RF Summary (accuracy / macro-F1) ================")
o = pd.DataFrame(rows); o = o[o.model == "RF 3-class"]
for mode in MODES:
    s = o[o["mode"] == mode].set_index("split")
    l = [x for x in lopo_all if x["mode"].iloc[0] == mode][0]
    print(f"{mode:5s} val={s.loc['val','accuracy']}/{s.loc['val','macro_f1']}  "
          f"test={s.loc['test','accuracy']}/{s.loc['test','macro_f1']}  "
          f"LOPO mean={l.accuracy.mean():.3f}/{l.macro_f1.mean():.3f}")