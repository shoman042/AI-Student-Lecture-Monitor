"""Compares Module B (3 classes) before and after adding p08 to training, and evaluates
on p09 (focused with head movement, unseen during training).

- original : trained on p01,p02,p04,p05
- + p08    : same as above + p08
  Evaluated on: val (p07), test (p06), and headmove (p09: all focused, metric = fraction
  predicted as focused).
  In calib mode: each person's baseline (including p09) = median of their own focused frames.

Run from project root:
    python -W ignore src/gaze_pose/train_b3_headmove.py            # comparison
    python -W ignore src/gaze_pose/train_b3_headmove.py --save     # + final calib model (train + val + p08 + p09, excluding p06)
Outputs: reports/module_b3_headmove.csv  (+ experiments/gaze_clf3_calib_final.joblib with --save)
"""
import sys
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

LABELS = ["focused", "head_down", "looking_away"]
FEATS = ["face", "pitch", "abs_yaw", "iris_dev", "r_left", "r_right"]
BASE = ["pitch", "yaw", "r_left", "r_right"]
BASE_SRC = {}   # p09 is a different person from p08: its baseline comes from its own focused frames

df = pd.read_csv("data/features/features.csv")
df = df[df.label.isin(LABELS)].reset_index(drop=True)
for p in ["p08", "p09"]:
    if p not in set(df.person):
        sys.exit(f"{p} is not in features.csv: run add_participants.py first")
base = df[(df.label == "focused") & (df.face == 1)].groupby("person")[BASE].median()

def prep(d, mode):
    d = d.copy()
    if mode == "calib":
        src = d["person"].map(lambda p: BASE_SRC.get(p, p))
        for c in BASE:
            d[c] = d[c] - src.map(base[c])
        d["iris_dev"] = (d["r_left"].abs() + d["r_right"].abs()) / 2
    else:
        d["iris_dev"] = ((d["r_left"] - 0.5).abs() + (d["r_right"] - 0.5).abs()) / 2
    d["abs_yaw"] = d["yaw"].abs()
    return d

def fit(d):
    f = d[FEATS].median()
    m = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    return m.fit(d[FEATS].fillna(f), d.label), f

rows = []
for mode in ["raw", "calib"]:
    d = prep(df, mode)
    sets = {"original": d[(d.split == "train") & (d.person != "p08")],
            "+ p08":    d[d.split == "train"]}
    for name, tr in sets.items():
        m, f = fit(tr)
        r = dict(mode=mode, train=name, n_train=len(tr))
        for sp, key in [("val", "p07"), ("test", "p06")]:
            te = d[d.split == sp]
            p = m.predict(te[FEATS].fillna(f))
            r[f"{key}_acc"] = round(accuracy_score(te.label, p), 3)
            r[f"{key}_F1"] = round(f1_score(te.label, p, average="macro", labels=LABELS), 3)
        hm = d[d.split == "headmove"]
        ph = pd.Series(m.predict(hm[FEATS].fillna(f)))
        r["p09_focused"] = round(float((ph == "focused").mean()), 3)
        r["p09_as_head_down"] = int((ph == "head_down").sum())
        r["p09_as_looking_away"] = int((ph == "looking_away").sum())
        rows.append(r)
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("reports/module_b3_headmove.csv", index=False)
print("saved -> reports/module_b3_headmove.csv")

if "--save" in sys.argv:
    d = prep(df, "calib")
    tr = d[d.split.isin(["train", "val", "headmove"])]
    m, f = fit(tr)
    joblib.dump((m, FEATS, f), "experiments/gaze_clf3_calib_final.joblib")
    print("saved -> experiments/gaze_clf3_calib_final.joblib | classes:", list(m.classes_), "| n_train:", len(tr))