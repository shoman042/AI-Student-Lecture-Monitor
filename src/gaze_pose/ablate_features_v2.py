"""Feature ablation for Module B (3 classes, calibrated, leave-one-person-out).

Run from project root:
    python -W ignore src/gaze_pose/ablate_features_v2.py                               # legacy features
    python -W ignore src/gaze_pose/ablate_features_v2.py data/features/features_v2.csv # + new eye features (v2)
Outputs: table in the terminal + reports/module_b3_feature_ablation.csv
"""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut

LABELS = ["focused", "head_down", "looking_away"]
path = sys.argv[1] if len(sys.argv) > 1 else "data/features/features.csv"
df = pd.read_csv(path)
df = df[df.label.isin(LABELS)].reset_index(drop=True)
V2 = "ax_left" in df.columns

BASE = ["pitch", "yaw", "r_left", "r_right"] + (["ax_left", "ax_right", "v_left", "v_right", "ear_left", "ear_right", "tilt"] if V2 else [])
base = df[(df.label == "focused") & (df.face == 1)].groupby("person")[BASE].median()
for c in BASE:
    df[c] = df[c] - df["person"].map(base[c])
df["abs_yaw"] = df["yaw"].abs()
df["iris_dev"] = (df["r_left"].abs() + df["r_right"].abs()) / 2
if V2:
    df["ax_dev"] = (df["ax_left"].abs() + df["ax_right"].abs()) / 2
    df["v_mean"] = (df["v_left"] + df["v_right"]) / 2
    df["ear_mean"] = (df["ear_left"] + df["ear_right"]) / 2

VARIANTS = {
    "full (current)":     ["face", "pitch", "abs_yaw", "iris_dev", "r_left", "r_right"],
    "no abs_yaw":         ["face", "pitch", "iris_dev", "r_left", "r_right"],
    "signed yaw":         ["face", "pitch", "yaw", "iris_dev", "r_left", "r_right"],
    "eyes + pitch":       ["face", "pitch", "iris_dev"],
    "eyes only":          ["face", "iris_dev", "r_left", "r_right"],
}
if V2:
    EYE2 = ["ax_left", "ax_right", "ax_dev", "v_mean", "ear_mean"]
    VARIANTS.update({
        "v2 eyes + pitch":        ["face", "pitch"] + EYE2,
        "v2 eyes + pitch + yaw":  ["face", "pitch", "abs_yaw"] + EYE2,
        "v2 eyes + pitch + tilt": ["face", "pitch", "tilt"] + EYE2,
        "v2 all":                 ["face", "pitch", "abs_yaw", "iris_dev", "tilt"] + EYE2,
        "v2 eyes only":           ["face"] + EYE2,
    })

rows = []
for name, feats in VARIANTS.items():
    pred = np.empty(len(df), dtype=object)
    for tr, te in LeaveOneGroupOut().split(df, groups=df.person):
        a, b = df.iloc[tr], df.iloc[te]
        f = a[feats].median()
        m = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
        m.fit(a[feats].fillna(f), a.label)
        pred[te] = m.predict(b[feats].fillna(f))
    df["pred"] = pred
    rec = lambda d, l: float((d[d.label == l].pred == l).mean())
    f1s = [f1_score(g.label, g.pred, average="macro", labels=LABELS) for _, g in df.groupby("person")]
    rows.append(dict(variant=name, mean_F1=round(float(np.mean(f1s)), 3),
                     rec_focused=round(rec(df, "focused"), 3),
                     rec_head_down=round(rec(df, "head_down"), 3),
                     rec_looking_away=round(rec(df, "looking_away"), 3),
                     p02_focused=round(rec(df[df.person == "p02"], "focused"), 3),
                     p06_focused=round(rec(df[df.person == "p06"], "focused"), 3)))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("reports/module_b3_feature_ablation.csv", index=False)
print("saved -> reports/module_b3_feature_ablation.csv")