"""Extracts additional eye features that remain invariant to head tilt, and appends them
to the legacy features.csv schema:
  ax_left / ax_right   : iris position between eye corners projected along the eye axis
                         (not the x-axis), so head tilt has no effect
  v_left / v_right     : iris offset perpendicular to the eye axis (positive = downward),
                         divided by eye width
  ear_left / ear_right : eye openness (eyelid height / eye width) - decreases when looking down
  tilt                 : angle of the inter-eye line in the image in degrees (head tilt)

Run from project root:   python -W ignore src/gaze_pose/extract_features_v2.py
Input  : data/features/features.csv     Output: data/features/features_v2.csv  (same columns + new ones)
Next   : python -W ignore src/gaze_pose/ablate_features.py data/features/features_v2.csv
"""
import numpy as np

EYES = {"left":  dict(a=33,  b=133, iris=468, up=159, lo=145),
        "right": dict(a=362, b=263, iris=473, up=386, lo=374)}
NEW = ["ax_left", "ax_right", "v_left", "v_right", "ear_left", "ear_right", "tilt"]


def eye_feats(P, e):
    a, b, ir = P(e["a"]), P(e["b"]), P(e["iris"])
    w = np.linalg.norm(b - a) + 1e-6
    u = (b - a) / w
    n = np.array([-u[1], u[0]])             # Perpendicular to eye axis (positive = downward in image)
    mid = (a + b) / 2
    ax = float(np.dot(ir - a, u) / w)
    v = float(np.dot(ir - mid, n) / w)
    ear = float(np.linalg.norm(P(e["up"]) - P(e["lo"])) / w)
    return ax, v, ear


def features_v2(frame, mesh):
    import cv2
    h, w = frame.shape[:2]
    res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark
    P = lambda i: np.array([lm[i].x * w, lm[i].y * h])
    axl, vl, el = eye_feats(P, EYES["left"])
    axr, vr, er = eye_feats(P, EYES["right"])
    d = P(263) - P(33)
    tilt = float(np.degrees(np.arctan2(d[1], d[0])))
    return dict(ax_left=axl, ax_right=axr, v_left=vl, v_right=vr, ear_left=el, ear_right=er, tilt=tilt)


def main():
    import cv2, pandas as pd, mediapipe as mp
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1)
    df = pd.read_csv("data/features/features.csv")
    rows = []
    for i, p in enumerate(df.filepath):
        img = cv2.imread(p)
        f = features_v2(img, mesh) if img is not None else None
        rows.append(f if f else {k: np.nan for k in NEW})
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(df)}")
    out = pd.concat([df, pd.DataFrame(rows)], axis=1)
    out.to_csv("data/features/features_v2.csv", index=False)
    print("saved -> data/features/features_v2.csv | face found:", f"{(~out.ear_left.isna()).mean():.1%}")


if __name__ == "__main__":
    main()