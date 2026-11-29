"""Inspects focused images in the dataset: do they include head movement with eyes on the screen?
And which images does the model misclassify?

Run from project root:   python -W ignore src/gaze_pose/inspect_focused.py

Outputs:
- In the terminal: per person, distribution of (calibrated pitch, abs_yaw, iris_dev) for focused images,
  and count of focused errors in leave-one-person-out.
- reports/focused_head_moved.jpg : top 12 focused images with the most head movement (across all people) ->
  shows whether the dataset contains the scenario you are referring to.
- reports/focused_errors.jpg      : focused images the model classified as non-focused (top 12 worst) with metrics.
"""
import numpy as np, pandas as pd, cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut

LABELS = ["focused", "head_down", "looking_away"]
FEATS = ["face", "pitch", "abs_yaw", "iris_dev", "r_left", "r_right"]
BASE = ["pitch", "yaw", "r_left", "r_right"]

df = pd.read_csv("data/features/features.csv")
df = df[df.label.isin(LABELS)].reset_index(drop=True)
base = df[(df.label == "focused") & (df.face == 1)].groupby("person")[BASE].median()
for c in BASE:
    df[c] = df[c] - df["person"].map(base[c])
df["abs_yaw"] = df["yaw"].abs()
df["abs_pitch"] = df["pitch"].abs()
df["iris_dev"] = (df["r_left"].abs() + df["r_right"].abs()) / 2

foc = df[(df.label == "focused") & (df.face == 1)]
print("== Focused images: head and eye movement magnitude after calibration (percentiles 50/90/100) ==")
for p, g in foc.groupby("person"):
    q = lambda c: " / ".join(f"{v:.1f}" if c != "iris_dev" else f"{v:.3f}" for v in g[c].quantile([.5, .9, 1.0]))
    print(f"{p}: n={len(g):3d} | |pitch| {q('abs_pitch')} | abs_yaw {q('abs_yaw')} | iris_dev {q('iris_dev')}")

proba = np.zeros((len(df), 3))
for tr, te in LeaveOneGroupOut().split(df, groups=df.person):
    a, b = df.iloc[tr], df.iloc[te]
    f = a[FEATS].median()
    m = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    m.fit(a[FEATS].fillna(f), a.label)
    p = m.predict_proba(b[FEATS].fillna(f))
    proba[te] = p[:, [list(m.classes_).index(c) for c in LABELS]]
df["pred"] = [LABELS[i] for i in proba.argmax(1)]
df["p_wrong"] = 1 - proba[:, 0]

fo = df[df.label == "focused"]
print("\n== Focused errors (leave-one-person-out) ==")
print(fo.assign(err=fo.pred != "focused").groupby("person").err.agg(["sum", "count"]).rename(
    columns={"sum": "errors", "count": "focused_frames"}).to_string())

def sheet(rows, path, cols=4, w=320):
    tiles = []
    for _, r in rows.iterrows():
        img = cv2.imread(r["filepath"])
        if img is None:
            continue
        h = int(img.shape[0] * w / img.shape[1])
        img = cv2.resize(img, (w, h))
        cv2.putText(img, f"{r['person']} pred={r['pred']}", (6, 18), 0, 0.5, (0, 255, 0), 1)
        cv2.putText(img, f"pitch {r['pitch']:.0f} yaw {r['abs_yaw']:.0f} iris {r['iris_dev']:.2f}",
                    (6, h - 8), 0, 0.5, (0, 255, 255), 1)
        tiles.append(img)
    if not tiles:
        print("No images:", path); return
    hh = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(path, grid); print("saved ->", path)

fo_face = fo[fo.face == 1].copy()
fo_face["motion"] = fo_face.abs_pitch / 10 + fo_face.abs_yaw / 15
sheet(fo_face.sort_values("motion", ascending=False).head(12), "reports/focused_head_moved.jpg")
sheet(fo[fo.pred != "focused"].sort_values("p_wrong", ascending=False).head(12), "reports/focused_errors.jpg")