"""Helps choose --min-conf for the pipeline: leave-one-person-out on the calib model (3 classes),
testing different confidence thresholds: if a non-focused class probability is below the threshold, it is treated as focused.
Prints for each threshold: false alarms (focused classified as non-focused) vs. recall for head_down and looking_away.

Run from project root:   python -W ignore src/gaze_pose/tune_min_conf.py
Selection rule: lowest threshold that lowers false alarms without dropping recall of the other classes too much.
(This evaluates on recorded single images; temporal smoothing --smooth improves further on top of this.)
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut

LABELS = ["focused", "head_down", "looking_away"]
FEATS = ["face", "pitch", "abs_yaw", "iris_dev", "r_left", "r_right"]
BASE = ["pitch", "yaw", "r_left", "r_right"]

df = pd.read_csv("data/features/features.csv")
df = df[df.label.isin(LABELS)].copy()
base = df[(df.label == "focused") & (df.face == 1)].groupby("person")[BASE].median()
for c in BASE:
    df[c] = df[c] - df["person"].map(base[c])
df["abs_yaw"] = df["yaw"].abs()
df["iris_dev"] = (df["r_left"].abs() + df["r_right"].abs()) / 2
df = df.reset_index(drop=True)

proba = np.zeros((len(df), 3))
for tr, te in LeaveOneGroupOut().split(df, groups=df.person):
    a, b = df.iloc[tr], df.iloc[te]
    f = a[FEATS].median()
    m = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    m.fit(a[FEATS].fillna(f), a.label)
    p = m.predict_proba(b[FEATS].fillna(f))
    proba[te] = p[:, [list(m.classes_).index(c) for c in LABELS]]

y = df.label.values
top = proba.argmax(1)
rows = []
for thr in [0.0, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8]:
    pred = np.array([LABELS[i] if (LABELS[i] == "focused" or proba[k, i] >= thr) else "focused"
                     for k, i in enumerate(top)])
    r = {l: float((pred[y == l] == l).mean()) for l in LABELS}
    rows.append(dict(min_conf=thr, accuracy=round(float((pred == y).mean()), 3),
                     false_alarm_rate=round(1 - r["focused"], 3),
                     recall_head_down=round(r["head_down"], 3),
                     recall_looking_away=round(r["looking_away"], 3)))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("reports/module_b3_min_conf.csv", index=False)
print("saved -> reports/module_b3_min_conf.csv")