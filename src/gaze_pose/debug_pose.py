
import cv2
import numpy as np
import mediapipe as mp
import glob
import os

MODEL_3D = np.array([
    [0, 0, 0],
    [0, 63.6, -12.5],
    [-43.3, -32.7, -26],
    [43.3, -32.7, -26],
    [-28.9, 28.9, -24.1],
    [28.9, 28.9, -24.1]
], dtype=np.float64)

IDX = [1, 152, 33, 263, 61, 291]

mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    refine_landmarks=True,
    max_num_faces=1
)

files = sorted(glob.glob("data/webcam/focused/p01_*.jpg"))[:10]

for path in files:
    img = cv2.imread(path)

    if img is None:
        continue

    h, w = img.shape[:2]
    result = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if not result.multi_face_landmarks:
        print(path, "No face detected")
        continue

    lm = result.multi_face_landmarks[0].landmark

    image_points = np.array([
        [lm[i].x * w, lm[i].y * h] for i in IDX
    ], dtype=np.float64)

    camera = np.array([
        [w, 0, w / 2],
        [0, w, h / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        MODEL_3D, image_points, camera, None
    )

    if not ok:
        print(path, "solvePnP failed")
        continue

    projected, _ = cv2.projectPoints(
        MODEL_3D, rvec, tvec, camera, None
    )

    errors = np.linalg.norm(
        image_points - projected.reshape(-1, 2), axis=1
    )

    rotation, _ = cv2.Rodrigues(rvec)
    angles = cv2.RQDecomp3x3(rotation)[0]

    print(os.path.basename(path))
    print("Pitch, Yaw, Roll:", np.round(angles, 2))
    print("Mean reprojection error:", round(errors.mean(), 2), "pixels")

    vis = img.copy()

    for i, (x, y) in enumerate(image_points):
        cv2.circle(vis, (int(x), int(y)), 5, (0, 255, 0), -1)
        cv2.putText(
            vis, str(IDX[i]),
            (int(x) + 5, int(y) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 0, 255), 1
        )

    cv2.imshow("Head Pose Landmarks", vis)

    key = cv2.waitKey(0)
    if key == 27:
        break

cv2.destroyAllWindows()
mesh.close()
