"""Tests the hypothesis: actual gaze direction = (head movement) minus (eye compensation).
When the head turns while the eyes stay on the screen, the eyes move opposite to the head
and cancel it out. The idea is to measure this relationship on focused frames and create
"residual" features: gx for horizontal and gy for vertical. When looking at the screen,
the residual stays near zero regardless of head movement.

Required before running (features_v2.csv must include p08 and p09):
    python -W ignore src/gaze_pose/extract_features_v2.py
Run from project root:
    python -W ignore src/gaze_pose/gaze_residual.py
Prints: (1) relationship between eye and head on focused frames (slope and R^2),
(2) comparison of variants on p07, p06, and p09.
(a and b are fitted on training focused frames only, excluding p07, p06, and p09.)
"""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import f1_score, recall_score

LABELS = ["focused", "head_down", "looking_away"]
BASE = ["pitch", "yaw", "r_left", "r_right", "ax_left", "ax_right", "v_left", "v_right"]
BASE_SRC = {}   # p09 is a different person from p08: its baseline comes from its own focused frames

df = pd.read_csv("data/features/features_v2.csv")
df = df[df.label.isin(LABELS)].reset_index(drop=True)
for p in ["p08", "p09"]:
    if p not in set(df.person):
        sys.exit(f"{p} is not in features_v2.csv: run extract_features_v2.py first")
base = df[(df.label == "focused") & (df.face == 1)].groupby("person")[BASE].median()
src = df["person"].map(lambda p: BASE_SRC.get(p, p))
for c in BASE:
    df[c] = df[c] - src.map(base[c])
df["abs_yaw"] = df["yaw"].abs()
df["iris_dev"] = (df["r_left"].abs() + df["r_right"].abs()) / 2
df["r_mean"] = (df["r_left"] + df["r_right"]) / 2
df["ax_mean"] = (df["ax_left"] + df["ax_right"]) / 2
df["v_mean"] = (df["v_left"] + df["v_right"]) / 2

train = df[df.split == "train"]
fit_rows = train[(train.label == "focused") & (train.face == 1)].dropna(subset=["yaw", "pitch", "r_mean", "ax_mean", "v_mean"])

def fit(xcol, ycol):
    m = HuberRegressor().fit(fit_rows[[xcol]], fit_rows[ycol])
    return m

mods = {"gx_r": (fit("r_mean", "yaw"), "r_mean", "yaw"),
        "gx_ax": (fit("ax_mean", "yaw"), "ax_mean", "yaw"),
        "gy": (fit("v_mean", "pitch"), "v_mean", "pitch")}
print("== Eye-head relationship on focused frames (train) ==")
for k, (m, xc, yc) in mods.items():
    print(f"{k:6s}: {yc}_c ≈ {m.coef_[0]:+.1f} * {xc}  | R² = {m.score(fit_rows[[xc]], fit_rows[yc]):.2f}")

d = df.copy()
for k, (m, xc, yc) in mods.items():
    ok = d[xc].notna()
    pred = pd.Series(np.nan, index=d.index)
    pred[ok] = m.predict(d.loc[ok, [xc]])
    d[k] = d[yc] - pred                       # Residual = actual movement - eye compensation
d["abs_gx_r"], d["abs_gx_ax"] = d["gx_r"].abs(), d["gx_ax"].abs()

print("\n== Mean |horizontal residual gx| (in degrees) per group ==")
print(d[d.face == 1].assign(g=lambda x: x.gx_ax.abs()).groupby(
    [d.person.where(d.person.isin(["p09", "p06", "p07"]), "train persons"), "label"]).g.mean().round(1).unstack().to_string())

FEATS = ["face", "pitch", "abs_yaw", "iris_dev", "r_left", "r_right"]
VARIANTS = {
    "current":                    FEATS,
    "current + residual (r)":     FEATS + ["abs_gx_r", "gy"],
    "residual only (r)":          ["face", "pitch", "abs_gx_r", "gy"],
    "current + residual (ax)":    FEATS + ["abs_gx_ax", "gy"],
    "residual only (ax)":         ["face", "pitch", "abs_gx_ax", "gy"],
}
tr = d[d.split == "train"]
rows = []
for name, feats in VARIANTS.items():
    f = tr[feats].median()
    m = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    m.fit(tr[feats].fillna(f), tr.label)
    r = dict(variant=name)
    for sp, key in [("val", "p07"), ("test", "p06")]:
        te = d[d.split == sp]
        p = m.predict(te[feats].fillna(f))
        r[f"{key}_F1"] = round(f1_score(te.label, p, average="macro", labels=LABELS), 3)
        r[f"{key}_away_rec"] = round(float(recall_score(te.label, p, labels=["looking_away"], average=None)[0]), 2)
    hm = d[d.split == "headmove"]
    ph = pd.Series(m.predict(hm[feats].fillna(f)))
    r["p09_focused"] = round(float((ph == "focused").mean()), 3)
    r["p09_as_away"] = int((ph == "looking_away").sum())
    rows.append(r)
out = pd.DataFrame(rows)
print("\n== Comparison (train: p01,p02,p04,p05,p08 — calibrated) ==")
print(out.to_string(index=False))
out.to_csv("reports/module_b3_gaze_residual.csv", index=False)
print("saved -> reports/module_b3_gaze_residual.csv")