"""Trains Module B using the "residual" approach: decisions based on gaze direction after
subtracting eye compensation from head movement.
  gx = yaw_c - (a * ax_mean + c1)     gy = pitch_c - (b * v_mean + c2)      (a,b,c1,c2 fitted on training focused frames via Huber)
  Model features: face, pitch, abs_gx_ax, gy

Trains on all participants except p06 (test): train + val + p08 + p09. Evaluates on p06 and
compares against the current model (same training data).
Run from project root (after extract_features_v2.py):
    python -W ignore src/gaze_pose/train_b3_residual.py
Output: experiments/gaze_clf3_resid.joblib  (dict containing model and parameters; detected automatically by pipeline)
Live test:  python src/temporal/pipeline.py --source 0 --gaze-model experiments/gaze_clf3_resid.joblib --debug
"""
import joblib
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import f1_score, recall_score

LABELS = ["focused", "head_down", "looking_away"]
BASE = ["pitch", "yaw", "r_left", "r_right", "ax_left", "ax_right", "v_left", "v_right"]
BASE_SRC = {}   # p09 is a different person from p08: its baseline comes from its own focused frames
CUR = ["face", "pitch", "abs_yaw", "iris_dev", "r_left", "r_right"]
RES = ["face", "pitch", "abs_gx_ax", "gy"]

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

train = df[df.split.isin(["train", "val", "headmove"])]
test = df[df.split == "test"]
fr = train[(train.label == "focused") & (train.face == 1)].dropna(subset=["yaw", "pitch", "ax_mean", "v_mean"])
mx = HuberRegressor().fit(fr[["ax_mean"]], fr["yaw"])
my = HuberRegressor().fit(fr[["v_mean"]], fr["pitch"])
print(f"yaw_c ≈ {mx.coef_[0]:+.1f} * ax_mean {mx.intercept_:+.2f}  (R²={mx.score(fr[['ax_mean']], fr['yaw']):.2f})")
print(f"pitch_c ≈ {my.coef_[0]:+.1f} * v_mean {my.intercept_:+.2f}  (R²={my.score(fr[['v_mean']], fr['pitch']):.2f})")

def add(d):
    d = d.copy()
    px = pd.Series(np.nan, index=d.index); ok = d["ax_mean"].notna()
    px[ok] = mx.predict(d.loc[ok, ["ax_mean"]])
    py = pd.Series(np.nan, index=d.index); ok = d["v_mean"].notna()
    py[ok] = my.predict(d.loc[ok, ["v_mean"]])
    d["abs_gx_ax"] = (d["yaw"] - px).abs()
    d["gy"] = d["pitch"] - py
    return d

tr, te = add(train), add(test)
models = {}
for name, feats in [("current", CUR), ("residual", RES)]:
    fill = tr[feats].median()
    m = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced").fit(tr[feats].fillna(fill), tr.label)
    p = m.predict(te[feats].fillna(fill))
    rec = recall_score(te.label, p, labels=LABELS, average=None, zero_division=0)
    print(f"{name:9s} on p06 (held-out): F1={f1_score(te.label, p, average='macro', labels=LABELS):.3f} | "
          + " ".join(f"{l}={r:.2f}" for l, r in zip(LABELS, rec)))
    models[name] = (m, feats, fill)

m, feats, fill = models["residual"]
joblib.dump(dict(clf=m, feats=feats, fill={k: float(v) for k, v in fill.items()},
                 resid=dict(mx_coef=float(mx.coef_[0]), mx_int=float(mx.intercept_),
                            my_coef=float(my.coef_[0]), my_int=float(my.intercept_))),
            "experiments/gaze_clf3_resid.joblib")
print("saved -> experiments/gaze_clf3_resid.joblib | n_train:", len(tr), "| classes:", list(m.classes_))