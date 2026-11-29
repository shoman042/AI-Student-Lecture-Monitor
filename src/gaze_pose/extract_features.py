import os, sys
import cv2, numpy as np, pandas as pd, mediapipe as mp
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import set_seed
set_seed(42)

mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True, refine_landmarks=True, max_num_faces=1)

# 3D face model with y pointing down (matching image coordinates) to avoid ±180 wrap
MODEL_3D = np.array([[0, 0, 0], [0, 63.6, -12.5],
                     [-43.3, -32.7, -26], [43.3, -32.7, -26],
                     [-28.9, 28.9, -24.1], [28.9, 28.9, -24.1]], dtype=np.float64)
IDX = [1, 152, 33, 263, 61, 291]   # nose, chin, eye-L, eye-R, mouth-L, mouth-R

def features(frame):
    h, w = frame.shape[:2]
    res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark
    P = lambda i: np.array([lm[i].x * w, lm[i].y * h])
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_3D, np.array([P(i) for i in IDX]), cam, None)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    pitch, yaw, roll = cv2.RQDecomp3x3(R)[0]
    # If wrap still occurs, map angle into [-90, 90]
    norm = lambda a: (a + 180) % 360 - 180
    pitch, yaw = norm(pitch), norm(yaw)
    roll = norm(roll - 180)
    def ratio(iris, a, b):
        return (P(iris)[0] - P(a)[0]) / (P(b)[0] - P(a)[0] + 1e-6)
    return [pitch, yaw, roll, ratio(468, 33, 133), ratio(473, 362, 263)]

if __name__ == "__main__":
    os.makedirs("data/features", exist_ok=True)
    rows = []
    for split in ["train", "val", "test"]:
        df = pd.read_csv(f"data/splits/webcam_{split}.csv")
        part_col = "participant" if "participant" in df.columns else None
        for _, r in df.iterrows():
            img = cv2.imread(r["filepath"])
            f = features(img) if img is not None else None
            person = r[part_col] if part_col else os.path.basename(r["filepath"]).split("_")[0]
            base = dict(filepath=r["filepath"], label=r["label"],
                        person=person, split=split)
            if f is None:
                rows.append({**base, "face": 0, "pitch": np.nan, "yaw": np.nan,
                             "roll": np.nan, "r_left": np.nan, "r_right": np.nan})
            else:
                rows.append({**base, "face": 1, "pitch": f[0], "yaw": f[1],
                             "roll": f[2], "r_left": f[3], "r_right": f[4]})
    out = pd.DataFrame(rows)
    out.to_csv("data/features/features.csv", index=False)
    print(out.groupby(["split", "label"])["face"].agg(["count", "mean"]).rename(
        columns={"mean": "face_detect_rate"}))
    print(out.groupby("label")[["pitch", "yaw", "r_left", "r_right"]].mean())