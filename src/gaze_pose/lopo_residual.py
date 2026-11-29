"""Verifies that the "residual" idea does not work only on p06, p07, and p09:
leave-one-person-out across all participants.
In each fold, one person is held out, and coefficients (a and b) are fitted on the remaining
participants' focused frames only (without leakage).
Compares: current  /  residual only (ax)  /  current + residual (ax)
Also evaluates on p09 (a different person, focused with head movement, never trained on
in these folds) in every fold.

Run from project root (after extract_features_v2.py):
    python -W ignore src/gaze_pose/lopo_residual.py
Outputs: summary table + per-person F1 table + reports/module_b3_lopo_residual.csv
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import f1_score

LABELS = ["focused", "head_down", "looking_away"]
BASE = ["pitch", "yaw", "r_left", "r_right", "ax_left", "ax_right", "v_left", "v_right"]
BASE_SRC = {}   # p09 is a different person from p08: its baseline comes from its own focused frames
FEATS = ["face", "pitch", "abs_yaw", "iris_dev", "r_left", "r_right"]
VARIANTS = {
    "current":                 FEATS,
    "residual only (ax)":      ["face", "pitch", "abs_gx_ax", "gy"],
    "current + residual (ax)": FEATS + ["abs_gx_ax", "gy"],
}

df = pd.read_csv("data/features/features_v2.csv")
df = df[df.label.isin(LABELS)].reset_index(drop=True)
base = df[(df.label == "focused") & (df.face == 1)].groupby("person")[BASE].median()
src = df["person"].map(lambda p: BASE_SRC.get(p, p))
for c in BASE:
    df[c] = df[c] - src.map(base[c])
df["abs_yaw"] = df["yaw"].abs()
df["iris_dev"] = (df["r_left"].abs() + df["r_right"].abs()) / 2
df["ax_mean"] = (df["ax_left"] + df["ax_right"]) / 2
df["v_mean"] = (df["v_left"] + df["v_right"]) / 2

persons = sorted(df[df.split != "headmove"].person.unique())
head = df[df.split == "headmove"]
rows = []
for h in persons:
    tr_all = df[(df.split != "headmove") & (df.person != h)]
    fr = tr_all[(tr_all.label == "focused") & (tr_all.face == 1)].dropna(subset=["yaw", "pitch", "ax_mean", "v_mean"])
    mx = HuberRegressor().fit(fr[["ax_mean"]], fr["yaw"])
    my = HuberRegressor().fit(fr[["v_mean"]], fr["pitch"])

    def add(d):
        d = d.copy()
        ok = d["ax_mean"].notna()
        px = pd.Series(np.nan, index=d.index); px[ok] = mx.predict(d.loc[ok, ["ax_mean"]])
        ok2 = d["v_mean"].notna()
        py = pd.Series(np.nan, index=d.index); py[ok2] = my.predict(d.loc[ok2, ["v_mean"]])
        d["abs_gx_ax"] = (d["yaw"] - px).abs()
        d["gy"] = d["pitch"] - py
        return d

    tr, te, hm = add(tr_all), add(df[df.person == h]), add(head)
    for name, feats in VARIANTS.items():
        f = tr[feats].median()
        m = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        m.fit(tr[feats].fillna(f), tr.label)
        p = pd.Series(m.predict(te[feats].fillna(f)), index=te.index)
        r = dict(person=h, variant=name,
                 F1=f1_score(te.label, p, average="macro", labels=LABELS))
        for l in LABELS:
            r[f"rec_{l}"] = float((p[te.label == l] == l).mean()) if (te.label == l).any() else np.nan
        ph = m.predict(hm[feats].fillna(f))      # p09 is a new person across all folds
        r["p09_focused"] = float((ph == "focused").mean())
        rows.append(r)

res = pd.DataFrame(rows)
res.to_csv("reports/module_b3_lopo_residual.csv", index=False)
summ = res.groupby("variant").agg(mean_F1=("F1", "mean"), std_F1=("F1", "std"),
                                  rec_focused=("rec_focused", "mean"),
                                  rec_head_down=("rec_head_down", "mean"),
                                  rec_looking_away=("rec_looking_away", "mean"),
                                  p09_focused=("p09_focused", "mean")).round(3)
print("== Summary (mean across participants) ==")
print(summ.loc[list(VARIANTS)].to_string())
print("\n== F1 per person ==")
print(res.pivot(index="person", columns="variant", values="F1").round(3)[list(VARIANTS)].to_string())
print("\n== Recall for focused per person ==")
print(res.pivot(index="person", columns="variant", values="rec_focused").round(3)[list(VARIANTS)].to_string())
print("saved -> reports/module_b3_lopo_residual.csv")