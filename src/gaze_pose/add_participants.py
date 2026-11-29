"""Adds p08 (training) and p09 (head-movement test) without touching the official splits (p01..p07).

What it does:
1. Backs up data/splits/*.csv and features.csv into data/splits/backup_pre_p08/ (once only).
2. p08: its images are added to data/splits/webcam_train.csv.
3. p09: its images are placed in a new file data/splits/webcam_headmove.csv (not part of official val or test).
4. Computes features for the new images using the same features function from extract_features.py and appends
     them to data/features/features.csv (split = train for p08, and headmove for p09). Can be run more than
     once (removes previous entries for those participants and re-adds them).

Run from project root:   python -W ignore src/gaze_pose/add_participants.py
"""
import glob, os, shutil, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join("src", "gaze_pose"))
LABELS = ["focused", "looking_away", "head_down", "phone"]
TRAIN_P, HEAD_P = "p08", "p09"

SPL = "data/splits"
BK = os.path.join(SPL, "backup_pre_p08")
if not os.path.exists(BK):
    os.makedirs(BK)
    for f in glob.glob(os.path.join(SPL, "webcam_*.csv")) + ["data/features/features.csv"]:
        if os.path.exists(f):
            shutil.copy(f, BK)
    print("backup ->", BK)


def rows_for(person):
    out = []
    for l in LABELS:
        for p in sorted(glob.glob(f"data/webcam/{l}/{person}_*.jpg")):
            out.append(dict(filename=os.path.basename(p), participant=person, label=l,
                            filepath=p.replace("\\", "/")))
    return pd.DataFrame(out, columns=["filename", "participant", "label", "filepath"])

new_train, new_head = rows_for(TRAIN_P), rows_for(HEAD_P)
print(f"{TRAIN_P}:", new_train.label.value_counts().to_dict(), "|", f"{HEAD_P}:", new_head.label.value_counts().to_dict())

tr = pd.read_csv(os.path.join(SPL, "webcam_train.csv"))
tr = tr[tr.participant != TRAIN_P]
pd.concat([tr, new_train], ignore_index=True).to_csv(os.path.join(SPL, "webcam_train.csv"), index=False)
new_head.to_csv(os.path.join(SPL, "webcam_headmove.csv"), index=False)

try:
    from extract_features import features
except Exception as e:
    sys.exit(f"Cannot import features from src/gaze_pose/extract_features.py: {e}")

import cv2
ft = pd.read_csv("data/features/features.csv")
ft = ft[~ft.person.isin([TRAIN_P, HEAD_P])]
rows = []
for df_, split in [(new_train, "train"), (new_head, "headmove")]:
    for r in df_.itertuples():
        img = cv2.imread(r.filepath)
        f = features(img) if img is not None else None
        base = dict(filepath=r.filepath, label=r.label, person=r.participant, split=split)
        if f is None:
            rows.append({**base, "face": 0, "pitch": np.nan, "yaw": np.nan, "roll": np.nan,
                         "r_left": np.nan, "r_right": np.nan})
        else:
            rows.append({**base, "face": 1, "pitch": f[0], "yaw": f[1], "roll": f[2],
                         "r_left": f[3], "r_right": f[4]})
new = pd.DataFrame(rows)
pd.concat([ft, new], ignore_index=True).to_csv("data/features/features.csv", index=False)
print(new.groupby(["person", "label"]).face.agg(["count", "mean"]).rename(columns={"mean": "face_rate"}))
print("saved -> data/features/features.csv | splits: webcam_train.csv (+p08) and webcam_headmove.csv (p09)")