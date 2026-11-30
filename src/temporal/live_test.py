"""Live camera (or video) test with no saving at all: no files, no video, no save options.
Module B (calibrated resid model) + Module A (YOLO for phone) + temporal logic + Attention Score,
displayed on screen only.

Run from project root (English keyboard):
    python -W ignore src/temporal/live_test.py
Keys:    q = quit    c = recalibrate (if your posture changes mid-session or someone else sits down)
Useful:  --debug (probabilities and angles on screen)   --hold 3   --source 0 or video path

First seconds calibration: sit still and look at the screen text.
(For recording and event-level evaluation use pipeline.py; this is for quick testing only.)
"""
import argparse, sys, time
from collections import deque
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (GazeModule, PhoneDetector, Alert, ScoreTracker, BEHAVIORS,
                      PHONE_ID, COCO_PHONE_ID)

CLASSES = ["focused", "head_down", "looking_away"]


def _r(v, n=1):
    return float("nan") if v is None else round(float(v), n)


def main():
    ap = argparse.ArgumentParser(description="Live test with no saving")
    ap.add_argument("--source", default="0", help="Camera index or video path")
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--grace", type=float, default=0.5)
    ap.add_argument("--yolo-every", type=int, default=3)
    ap.add_argument("--phone-source", choices=["coco", "yolo", "coco+yolo"], default="coco")
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--min-area", type=float, default=0.003)
    ap.add_argument("--max-aspect", type=float, default=2.5)
    ap.add_argument("--gaze-model", default="experiments/gaze_clf3_resid.joblib")
    ap.add_argument("--yolo-weights", default="experiments/full_ft/weights/best.pt")
    ap.add_argument("--coco-weights", default="yolov8n.pt")
    ap.add_argument("--calib-seconds", type=float, default=3.0)
    ap.add_argument("--smooth", type=float, default=0.8)
    ap.add_argument("--min-conf", type=float, default=0.55)
    ap.add_argument("--adapt", type=float, default=0.0,
                    help="Slow posture-drift correction (0 = off, e.g., 0.05)")
    ap.add_argument("--tracking", action="store_true")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    import cv2
    live = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if live else a.source)
    if not cap.isOpened():
        sys.exit(f"Cannot open source: {a.source}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0

    gaze = GazeModule(a.gaze_model, static=not a.tracking)
    dets = []
    if a.phone_source in ("yolo", "coco+yolo"):
        dets.append(PhoneDetector(a.yolo_weights, a.yolo_every, PHONE_ID, "using_phone", a.conf))
    if a.phone_source in ("coco", "coco+yolo"):
        dets.append(PhoneDetector(a.coco_weights, a.yolo_every, COCO_PHONE_ID, "cell phone", a.conf,
                                  a.min_area, a.max_aspect))

    alerts = {b: Alert(b, a.hold, a.grace) for b in BEHAVIORS}
    score = ScoreTracker()
    stem = Path(a.gaze_model).stem
    calibrating = "calib" in stem or "resid" in stem
    cal_start, calib_buf, cal_tries = None, [], 0
    base0, last_adapt_t = None, None
    smooth_buf = deque()
    idx, t_start, t = 0, time.perf_counter(), 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = (time.perf_counter() - t_start) if live else idx / fps_src
        face, state, probs, row, _, _ = gaze.predict(frame)

        if calibrating:                                   # ---------- Calibration phase
            if cal_start is None:
                cal_start = t
            if gaze.last_raw is not None:
                calib_buf.append([gaze.last_raw[k] for k in GazeModule.BKEYS])
            left = a.calib_seconds - (t - cal_start)
            if left <= 0:
                arr = np.array(calib_buf) if calib_buf else np.zeros((0, len(GazeModule.BKEYS)))
                if len(arr) >= 10:
                    med = np.median(arr, axis=0)
                    sd = 1.4826 * np.median(np.abs(arr - med), axis=0)
                    stable = sd[0] <= 6 and sd[1] <= 8 and sd[2] <= 0.07 and sd[3] <= 0.07
                    cal_tries += 1
                    if stable or cal_tries >= 3:
                        gaze.set_baseline(med)
                        base0 = dict(gaze.baseline)
                        calibrating, cal_tries = False, 0
                        if not stable:
                            print("Warning: calibration is unstable, press c and retry while still")
                    else:
                        cal_start, calib_buf = t, []     # Moved too much: retry
                else:
                    cal_start, calib_buf = t, []
            vis = frame.copy()
            cv2.putText(vis, "CALIBRATING: look at the screen center, stay still", (10, 30), 0, 0.8, (0, 255, 255), 2)
            cv2.putText(vis, f"{max(left, 0):.1f}s  face={int(face)}", (10, 62), 0, 0.8, (0, 255, 255), 2)
            cv2.imshow("Lecture monitor (q quit, c recalibrate)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            idx += 1
            continue

        # Temporal smoothing + bias toward focused when confidence is low
        smooth_buf.append((t, probs))
        while smooth_buf and t - smooth_buf[0][0] > a.smooth:
            smooth_buf.popleft()
        probs = {c: float(np.mean([p.get(c, 0.0) for _, p in smooth_buf])) for c in CLASSES}
        state = max(probs, key=probs.get)
        if state != "focused" and probs[state] < a.min_conf:
            state = "focused"

        boxes = []
        for d in dets:
            bx, _ = d.step(frame, idx)
            boxes += bx
        flags = {"looking_away": state == "looking_away", "head_down": state == "head_down",
                 "phone": len(boxes) > 0}
        active = [b for b in BEHAVIORS if alerts[b].update(flags[b], t)]
        score.update(t, bool(active), face)
        sc = score.score(t)

        if (a.adapt > 0 and base0 is not None and not active and state == "focused"
                and probs["focused"] >= 0.8 and gaze.last_raw is not None):
            dt = min(max(t - last_adapt_t, 0.0), 0.5) if last_adapt_t is not None else 0.0
            lim = dict(pitch=8.0, yaw=10.0, r_left=0.05, r_right=0.05)
            for k, L in lim.items():
                nb = gaze.baseline[k] + a.adapt * dt * (gaze.last_raw[k] - gaze.baseline[k])
                gaze.baseline[k] = float(np.clip(nb, base0[k] - L, base0[k] + L))
        last_adapt_t = t

        vis = frame.copy()
        for (x1, y1, x2, y2, c, lab) in boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"{lab} {c:.2f}", (x1, max(15, y1 - 5)), 0, 0.6, (0, 0, 255), 2)
        cv2.putText(vis, f"{state} ({probs[state]:.2f})  face={int(face)}", (10, 28), 0, 0.8, (0, 255, 0), 2)
        cv2.putText(vis, f"Score {sc:5.1f}  t={t:5.1f}s", (10, 58), 0, 0.8, (255, 255, 0), 2)
        for i, b in enumerate(active):
            cv2.putText(vis, f"ALERT: {b}", (10, 90 + 30 * i), 0, 0.9, (0, 0, 255), 3)
        if a.debug:
            hh = vis.shape[0]
            cv2.putText(vis, " ".join(f"{c[:4]} {probs.get(c, 0):.2f}" for c in CLASSES),
                        (10, hh - 40), 0, 0.6, (255, 255, 255), 2)
            cv2.putText(vis, f"pitch {_r(row.get('pitch'))}  |yaw| {_r(row.get('abs_yaw'))}  iris_dev {_r(row.get('iris_dev'), 2)}",
                        (10, hh - 12), 0, 0.6, (255, 255, 255), 2)
        cv2.imshow("Lecture monitor (q quit, c recalibrate)", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):                                  # Recalibrate
            gaze.set_baseline(None)
            calibrating, cal_start, calib_buf, cal_tries = True, None, [], 0
            smooth_buf.clear()
            base0 = None
        idx += 1

    for al in alerts.values():
        al.finish()
    score.finish(t)
    cap.release()
    cv2.destroyAllWindows()
    print(f"Test finished | score={score.score(t):.1f} | alerts: "
          + " ".join(f"{b}={len(alerts[b].events)}" for b in BEHAVIORS) + " | (nothing saved)")


if __name__ == "__main__":
    main()