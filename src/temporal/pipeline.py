"""Module C: connects Module B (gaze) + YOLO (phone) + temporal logic + Attention Score.

Examples:
  Live camera   :  python src/temporal/pipeline.py --source 0
  No-save test  :  python src/temporal/pipeline.py --no-save
  Recorded video:  python src/temporal/pipeline.py --source data/sessions/session01.mp4 --no-show
  Experiments   :  --hold 2|3|4|5   --yolo-every 1|2|3|5
  Phone source  :  --phone-source coco | yolo | coco+yolo     (default coco)
     coco = pretrained YOLO (cell phone) draws a box around the phone itself
     yolo = our model trained on the classroom (using_phone = student using a phone)
     coco+yolo = both together (OR)
  Module B (3 states: focused/head_down/looking_away) no longer handles phone detection.
  Diagnostics   :  --debug  displays probabilities of the three states and angle values on screen

Outputs in reports/pipeline/<name>__<tag>/ :
  frames.csv (per-frame state) , alerts.csv (alerts) , summary.json (score, FPS, and latency)

Definitions:
- An alert triggers when a behavior persists for >= hold seconds (gaps shorter than grace seconds are ignored).
- T_violation = time during which at least one alert is active (without double counting).
- T_valid = session duration - face-absence duration (absence = face missing for more than 10 continuous seconds).
- Score = 100 * (1 - T_violation / T_valid)  clamped between 0 and 100.
"""
import argparse, csv, json, sys, time
from collections import deque
from pathlib import Path
import numpy as np

ABSENT_S = 10.0          # Face missing for longer than this = student is not present
PHONE_ID = 4             # using_phone in our model
COCO_PHONE_ID = 67       # cell phone in COCO
BEHAVIORS = ["looking_away", "head_down", "phone"]

# --guided: guided test session; screen tells you what to do, and ground truth is logged automatically (no video)
GUIDE_FULL = [("Read and move your head; eyes stay on the screen", None, 30),
         ("LOOK DOWN (keyboard or lap)", "head_down", 10),
         ("Back to the screen", None, 5),
         ("LOOK LEFT, away from the screen", "looking_away", 10),
         ("Back to the screen", None, 5),
         ("LOOK RIGHT, away from the screen", "looking_away", 10),
         ("Back to the screen", None, 5),
         ("HOLD YOUR PHONE in front of the camera", "phone", 10),
         ("Back to the screen", None, 5),
         ("Hold a PEN or GLASSES in front of the camera (no alert expected)", None, 10),
         ("Done", None, 2)]
# --guided move: false-alarm test with head movement only (eyes on screen the whole time): any alert = false alarm
GUIDE_MOVE = [("Tilt your head LEFT and RIGHT; eyes on the screen", None, 10),
              ("Turn your head slightly LEFT and RIGHT; eyes on the screen", None, 10),
              ("Lean IN and OUT; eyes on the screen", None, 10),
              ("Look at the 4 CORNERS of the screen, moving your head too", None, 10),
              ("Move your head in a slow CIRCLE; eyes on the screen center", None, 10),
              ("Read normally and shift in your seat; eyes on the screen", None, 10),
              ("Done", None, 2)]
GUIDE = GUIDE_FULL
GUIDE_REACT = 1.0        # Reaction grace second after instructions appear
GUIDE_TOTAL = sum(d for _, _, d in GUIDE_FULL)


def guide_phase(el, sched=None):
    """(phase index, seconds remaining in it) at elapsed time el from start of guided session."""
    sched = sched or GUIDE_FULL
    t0 = 0.0
    for i, (_, _, d) in enumerate(sched):
        if el < t0 + d:
            return i, t0 + d - el
        t0 += d
    return len(sched) - 1, 0.0


def guide_gt(guide_t0, el_last, sched=None):
    """Ground-truth events for phases that actually started (on the same time base as alerts.csv)."""
    sched = sched or GUIDE_FULL
    rows, t0 = [], 0.0
    for _, beh, d in sched:
        if beh and min(t0 + d, el_last) - (t0 + GUIDE_REACT) >= 3.0:     # Phase actually executed (at least 3 seconds)
            rows.append(dict(behavior=beh, start_s=round(guide_t0 + t0 + GUIDE_REACT, 2),
                             end_s=round(guide_t0 + min(t0 + d, el_last), 2)))
        t0 += d
    return rows


# ---------------------------------------------------------------- Temporal logic
class Alert:
    def __init__(self, name, hold, grace, duty=0.7):
        self.name, self.hold, self.grace, self.duty = name, hold, grace, duty
        self.t_on = self.t_last = self.t_act = None
        self.on_time, self.prev_t = 0.0, None     # Time the behavior is actually active (prevents flicker alerts)
        self.active = False
        self.events, self.suppressed = [], 0

    def update(self, flag, t):
        dt = 0.0 if self.prev_t is None else min(max(t - self.prev_t, 0.0), 0.5)
        self.prev_t = t
        if flag:
            if self.t_on is None:
                self.t_on, self.on_time = t, 0.0
            else:
                self.on_time += dt
            self.t_last = t
        elif self.t_on is not None and t - self.t_last > self.grace:
            self._close()
        # Activation: behavior is currently active, lasted hold seconds, and was active for at least duty of that window
        if (flag and self.t_on is not None and not self.active and t - self.t_on >= self.hold
                and self.on_time >= self.duty * (t - self.t_on)):
            self.active, self.t_act = True, t
        return self.active

    def _close(self):
        if self.active:
            self.events.append(dict(behavior=self.name, onset_s=round(self.t_on, 2),
                                    start_s=round(self.t_act, 2), end_s=round(self.t_last, 2)))
        else:
            self.suppressed += 1
        self.t_on = self.t_act = None
        self.on_time = 0.0
        self.active = False

    def finish(self):
        if self.t_on is not None:
            self._close()


class ScoreTracker:
    def __init__(self, absent_s=ABSENT_S):
        self.absent_s = absent_s
        self.prev_t = self.miss_start = None
        self.total = self.viol = self.absent = 0.0

    def update(self, t, any_active, face):
        if self.prev_t is not None:
            dt = min(max(t - self.prev_t, 0.0), 1.0)
            self.total += dt
            if any_active:
                self.viol += dt
        self.prev_t = t
        if face:
            self._flush(t)
        elif self.miss_start is None:
            self.miss_start = t

    def _flush(self, t):
        if self.miss_start is not None and t - self.miss_start >= self.absent_s:
            self.absent += t - self.miss_start
        self.miss_start = None

    def finish(self, t):
        self._flush(t)

    def valid(self, t):
        ongoing = 0.0
        if self.miss_start is not None and t - self.miss_start >= self.absent_s:
            ongoing = t - self.miss_start
        return max(self.total - self.absent - ongoing, 1e-6)

    def score(self, t):
        return float(np.clip(100 * (1 - self.viol / self.valid(t)), 0, 100))


# ---------------------------------------------------------------- Module B
class GazeModule:
    MODEL_3D = np.array([[0, 0, 0], [0, 63.6, -12.5], [-43.3, -32.7, -26], [43.3, -32.7, -26],
                         [-28.9, 28.9, -24.1], [28.9, 28.9, -24.1]], dtype=np.float64)
    IDX = [1, 152, 33, 263, 61, 291]
    EYES = {"left": dict(a=33, b=133, iris=468), "right": dict(a=362, b=263, iris=473)}
    BKEYS = ("pitch", "yaw", "r_left", "r_right", "ax_left", "ax_right", "v_left", "v_right")

    def __init__(self, path, static=True):
        import joblib, mediapipe as mp, pandas as pd
        self.pd = pd
        obj = joblib.load(path)
        self.resid = None          # Residual parameters (if model is gaze_clf3_resid)
        if isinstance(obj, dict):
            self.clf, self.feats, self.fill, self.resid = obj["clf"], obj["feats"], obj["fill"], obj["resid"]
        else:
            self.clf, self.feats, self.fill = obj
        self.baseline = None      # dict(pitch, yaw, r_left, r_right) after calibration
        self.last_raw = None      # Latest raw features (for calibration)
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static, refine_landmarks=True, max_num_faces=1)

    def _features(self, frame):
        import cv2
        h, w = frame.shape[:2]
        res = self.mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        P = lambda i: np.array([lm[i].x * w, lm[i].y * h])
        cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(self.MODEL_3D, np.array([P(i) for i in self.IDX]), cam, None)
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = cv2.RQDecomp3x3(R)[0]
        norm = lambda a: (a + 180) % 360 - 180
        pitch, yaw, roll = norm(pitch), norm(yaw), norm(roll)
        ratio = lambda iris, a, b: (P(iris)[0] - P(a)[0]) / (P(b)[0] - P(a)[0] + 1e-6)
        r_left, r_right = ratio(468, 33, 133), ratio(473, 362, 263)
        def eye(e):                               # Matches extract_features_v2.py calculation
            a, b, ir = P(e["a"]), P(e["b"]), P(e["iris"])
            w_ = np.linalg.norm(b - a) + 1e-6
            u = (b - a) / w_
            n = np.array([-u[1], u[0]])
            return float(np.dot(ir - a, u) / w_), float(np.dot(ir - (a + b) / 2, n) / w_)
        ax_l, v_l = eye(self.EYES["left"])
        ax_r, v_r = eye(self.EYES["right"])
        return dict(face=1, pitch=pitch, yaw=yaw, abs_yaw=abs(yaw), roll=roll,
                    iris_dev=(abs(r_left - 0.5) + abs(r_right - 0.5)) / 2,
                    r_left=r_left, r_right=r_right,
                    ax_left=ax_l, ax_right=ax_r, v_left=v_l, v_right=v_r)

    def set_baseline(self, b):
        self.baseline = None if b is None else dict(zip(self.BKEYS, map(float, b)))

    def _calibrate(self, f):
        # Matches train_b3.py equations in calib mode
        b = self.baseline
        rl, rr = f["r_left"] - b["r_left"], f["r_right"] - b["r_right"]
        out = dict(face=1, pitch=f["pitch"] - b["pitch"], yaw=f["yaw"] - b["yaw"],
                   abs_yaw=abs(f["yaw"] - b["yaw"]), roll=f["roll"],
                   iris_dev=(abs(rl) + abs(rr)) / 2, r_left=rl, r_right=rr)
        if self.resid:                            # Residual formulation (matches train_b3_residual.py)
            r = self.resid
            ax_m = ((f["ax_left"] - b["ax_left"]) + (f["ax_right"] - b["ax_right"])) / 2
            v_m = ((f["v_left"] - b["v_left"]) + (f["v_right"] - b["v_right"])) / 2
            out["abs_gx_ax"] = abs(out["yaw"] - (r["mx_coef"] * ax_m + r["mx_int"]))
            out["gy"] = out["pitch"] - (r["my_coef"] * v_m + r["my_int"])
        return out

    def predict(self, frame):
        t0 = time.perf_counter()
        f = self._features(frame)
        self.last_raw = f
        if f and self.baseline is not None:
            f = self._calibrate(f)
        t1 = time.perf_counter()
        row = f if f else dict(face=0, pitch=np.nan, abs_yaw=np.nan, roll=np.nan,
                               iris_dev=np.nan, r_left=np.nan, r_right=np.nan,
                               abs_gx_ax=np.nan, gy=np.nan)
        X = self.pd.DataFrame([[row.get(k, np.nan) for k in self.feats]], columns=self.feats).fillna(self.fill)
        proba = self.clf.predict_proba(X)[0]
        classes = [str(c) for c in self.clf.classes_]
        probs = dict(zip(classes, map(float, proba)))
        state = classes[int(np.argmax(proba))]
        t2 = time.perf_counter()
        return bool(f), state, probs, row, (t1 - t0) * 1000, (t2 - t1) * 1000


# ---------------------------------------------------------------- Module A
class PhoneDetector:
    def __init__(self, weights, every, class_id, label, conf=0.25, min_area=0.0, max_aspect=99.0):
        from ultralytics import YOLO
        self.model, self.every, self.conf = YOLO(weights), max(1, every), conf
        self.class_id, self.label = class_id, label
        self.min_area, self.max_aspect = min_area, max_aspect
        self.boxes = []

    def step(self, frame, idx):
        if idx % self.every != 0:
            return self.boxes, 0.0
        t0 = time.perf_counter()
        r = self.model.predict(frame, imgsz=640, conf=self.conf, verbose=False)[0]
        H, W = frame.shape[:2]
        keep = []
        for b in r.boxes:
            if int(b.cls) != self.class_id:
                continue
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            w, h = x2 - x1, y2 - y1
            if w * h < self.min_area * W * H:
                continue
            if max(w, h) / max(1, min(w, h)) > self.max_aspect:
                continue
            keep.append((x1, y1, x2, y2, float(b.conf), self.label))
        self.boxes = keep
        return self.boxes, (time.perf_counter() - t0) * 1000


# ---------------------------------------------------------------- Execution
def _r(v, n=3):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--hold", type=float, default=3.0)
    ap.add_argument("--grace", type=float, default=0.5)
    ap.add_argument("--yolo-every", type=int, default=3)
    ap.add_argument("--phone-source", choices=["coco", "yolo", "coco+yolo"], default="coco")
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--gaze-model", default="experiments/gaze_clf3_resid.joblib")
    ap.add_argument("--calibrate", action="store_true",
                    help="Calibrate at start of session (enabled automatically if model name includes calib)")
    ap.add_argument("--calib-seconds", type=float, default=8.0)
    ap.add_argument("--adapt", type=float, default=0.0,
                    help="Slow baseline drift correction over time (rate per second, 0 = off, e.g., 0.05)")
    ap.add_argument("--smooth", type=float, default=0.8,
                    help="Probability smoothing window in seconds (0 = no smoothing)")
    ap.add_argument("--min-conf", type=float, default=0.55,
                    help="Minimum probability to accept a non-focused state; otherwise treated as focused (reduces false alarms)")
    ap.add_argument("--yolo-weights", default="experiments/full_ft/weights/best.pt")
    ap.add_argument("--coco-weights", default="yolov8n.pt")
    ap.add_argument("--phone-model", default=None,
                    help="our single-class phone detector (class 0) used INSTEAD of COCO cell phone, "
                         "e.g. experiments/phone_auto/weights/best.pt. Default: COCO")
    ap.add_argument("--tracking", action="store_true",
                    help="Track face across frames (faster, but differs from feature extraction used in training)")
    ap.add_argument("--min-area", type=float, default=0.003,
                    help="Minimum phone box area as a fraction of frame area (filters small boxes)")
    ap.add_argument("--max-aspect", type=float, default=2.5,
                    help="Maximum box aspect ratio (filters pens and glasses)")
    ap.add_argument("--guided", nargs="?", const="full", choices=["full", "move"], default=None,
                    help="Guided test session: full (all states) or move (head movement only, any alert = false alarm); gt.csv is saved automatically")
    ap.add_argument("--no-save", action="store_true",
                    help="Plain test run: writes no files (frames/alerts/summary/gt/video), summary is printed only")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if "calib" in Path(a.gaze_model).stem or "resid" in Path(a.gaze_model).stem:
        a.calibrate = True

    import cv2
    live = a.source.isdigit()
    sched = GUIDE_MOVE if a.guided == "move" else GUIDE_FULL
    sched_total = sum(d for _, _, d in sched)
    cap = cv2.VideoCapture(int(a.source) if live else a.source)
    if not cap.isOpened():
        sys.exit(f"Cannot open source: {a.source}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    name = "live" if live else Path(a.source).stem
    tag = a.tag or f"h{a.hold:g}_{a.phone_source}{'_pm' if a.phone_model else ''}_y{a.yolo_every}"
    out = Path("reports/pipeline") / f"{name}__{tag}"
    if not a.no_save:
        out.mkdir(parents=True, exist_ok=True)

    gaze = GazeModule(a.gaze_model, static=not a.tracking)
    dets = []
    if a.phone_source in ("yolo", "coco+yolo"):
        dets.append(PhoneDetector(a.yolo_weights, a.yolo_every, PHONE_ID, "using_phone", a.conf))
    if a.phone_source in ("coco", "coco+yolo"):
        if a.phone_model:      # our webcam-trained single-class model (class 0)
            dets.append(PhoneDetector(a.phone_model, a.yolo_every, 0, "phone", a.conf,
                                      a.min_area, a.max_aspect))
        else:
            dets.append(PhoneDetector(a.coco_weights, a.yolo_every, COCO_PHONE_ID, "cell phone", a.conf,
                                      a.min_area, a.max_aspect))

    alerts = {b: Alert(b, a.hold, a.grace) for b in BEHAVIORS}
    score = ScoreTracker()
    lat = dict(mp=[], rf=[], yolo=[], frame=[])
    classes = ["focused", "head_down", "looking_away"]
    calibrating, cal_start, calib_buf, cal_tries = a.calibrate, None, [], 0
    guide_t0, guide_el = None, 0.0
    base0, last_adapt_t = None, None      # Initial baseline + last update time (for --adapt)
    smooth_buf = deque()

    fh = wr = None
    if not a.no_save:
        fh = open(out / "frames.csv", "w", newline="")
        wr = csv.writer(fh)
        wr.writerow(["frame", "t_s", "face", "state", "prob", "pitch", "abs_yaw", "iris_dev"]
                    + [f"p_{c}" for c in classes] + ["det_phone", "det_conf", "active_alerts", "score"])
    writer, idx, t_start, t = None, 0, time.perf_counter(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tf0 = time.perf_counter()
        t = (time.perf_counter() - t_start) if live else idx / fps_src

        face, state, probs, row, t_mp, t_rf = gaze.predict(frame)
        if calibrating:
            if cal_start is None:
                cal_start = t
            if gaze.last_raw is not None:
                calib_buf.append([gaze.last_raw[k] for k in GazeModule.BKEYS])
            left = a.calib_seconds - (t - cal_start)
            if left <= 0:
                arr = np.array(calib_buf) if calib_buf else np.zeros((0, len(GazeModule.BKEYS)))
                if len(arr) >= 10:
                    med = np.median(arr, axis=0)
                    sd = 1.4826 * np.median(np.abs(arr - med), axis=0)     # Robust spread
                    stable = sd[0] <= 6 and sd[1] <= 8 and sd[2] <= 0.07 and sd[3] <= 0.07
                    cal_tries += 1
                    print(f"calibration try {cal_tries}: spread pitch={sd[0]:.1f} yaw={sd[1]:.1f} "
                          f"r_left={sd[2]:.3f} r_right={sd[3]:.3f}  ({'stable' if stable else 'UNSTABLE'})")
                    if stable or cal_tries >= 3:
                        gaze.set_baseline(med)
                        calibrating, cal_tries = False, 0
                        base0 = dict(gaze.baseline)
                        print("baseline:", {k: round(v, 3) for k, v in gaze.baseline.items()})
                        if not stable:
                            print("WARNING: calibration is unstable, press c and recalibrate while still and looking at screen text")
                    else:
                        print("Calibration unstable: move less and look at the screen text")
                        cal_start, calib_buf = t, []
                else:                                   # Face not visible enough: retry
                    cal_start, calib_buf = t, []
            if not a.no_show:
                vis = frame.copy()
                cv2.putText(vis, "CALIBRATING: look at the screen normally", (10, 30), 0, 0.8, (0, 255, 255), 2)
                cv2.putText(vis, f"{max(left, 0):.1f}s  face={int(face)}", (10, 62), 0, 0.8, (0, 255, 255), 2)
                cv2.imshow("Lecture monitor (q = quit)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            idx += 1
            continue
        if a.guided:
            if guide_t0 is None:
                guide_t0 = t
            guide_el = t - guide_t0
            if guide_el >= sched_total:
                break
        # Temporal probability smoothing + bias toward focused when confidence is low
        smooth_buf.append((t, probs))
        while smooth_buf and t - smooth_buf[0][0] > a.smooth:
            smooth_buf.popleft()
        probs = {c: float(np.mean([p.get(c, 0.0) for _, p in smooth_buf])) for c in classes}
        state = max(probs, key=probs.get)
        if state != "focused" and probs[state] < a.min_conf:
            state = "focused"
        boxes, t_y = [], 0.0
        for d in dets:
            bx, ty = d.step(frame, idx)
            boxes += bx
            t_y += ty
        det_phone = len(boxes) > 0
        phone = det_phone
        flags = {"looking_away": state == "looking_away", "head_down": state == "head_down",
                 "phone": phone}
        active = [b for b in BEHAVIORS if alerts[b].update(flags[b], t)]
        # Slow posture-drift correction: only when state is focused with high confidence and no alert is active,
        # with a max deviation cap from initial baseline (so baseline does not slowly chase a distant gaze)
        if (a.adapt > 0 and base0 is not None and not active and state == "focused"
                and probs["focused"] >= 0.8 and gaze.last_raw is not None):
            dt = min(max(t - last_adapt_t, 0.0), 0.5) if last_adapt_t is not None else 0.0
            lim = dict(pitch=8.0, yaw=10.0, r_left=0.05, r_right=0.05)
            for k, L in lim.items():
                nb = gaze.baseline[k] + a.adapt * dt * (gaze.last_raw[k] - gaze.baseline[k])
                gaze.baseline[k] = float(np.clip(nb, base0[k] - L, base0[k] + L))
        last_adapt_t = t
        score.update(t, bool(active), face)
        sc = score.score(t)

        lat["mp"].append(t_mp); lat["rf"].append(t_rf)
        if t_y:
            lat["yolo"].append(t_y)
        if wr:
            wr.writerow([idx, round(t, 3), int(face), state, round(probs[state], 3),
                         _r(row["pitch"], 1), _r(row["abs_yaw"], 1), _r(row["iris_dev"], 3)]
                        + [round(probs.get(c, 0.0), 3) for c in classes]
                        + [int(det_phone), round(max([b[4] for b in boxes], default=0.0), 3),
                           "|".join(active), round(sc, 1)])

        if not a.no_show or a.save_video:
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
                cv2.putText(vis, " ".join(f"{c[:4]} {probs.get(c, 0):.2f}" for c in classes),
                            (10, hh - 40), 0, 0.6, (255, 255, 255), 2)
                cv2.putText(vis, f"pitch {_r(row['pitch'], 1)}  |yaw| {_r(row['abs_yaw'], 1)}  iris_dev {_r(row['iris_dev'], 2)}",
                            (10, hh - 12), 0, 0.6, (255, 255, 255), 2)
            if a.guided and guide_t0 is not None:
                gi, left = guide_phase(guide_el, sched)
                hh = vis.shape[0]
                cv2.putText(vis, f"{sched[gi][0]}  [{left:3.0f}s]", (10, hh - 80), 0, 0.7, (0, 200, 255), 2)
                if left <= 3 and gi + 1 < len(sched):
                    cv2.putText(vis, f"NEXT: {sched[gi + 1][0]}", (10, hh - 105), 0, 0.6, (200, 200, 200), 2)
            if a.save_video and not a.no_save:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))
                writer.write(vis)
            if not a.no_show:
                cv2.imshow("Lecture monitor (q = quit)", vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("c") and a.calibrate and not a.guided:      # Recalibrate
                    gaze.set_baseline(None)
                    calibrating, cal_start, calib_buf, cal_tries = True, None, [], 0
                    smooth_buf.clear()
                    base0 = None
        lat["frame"].append((time.perf_counter() - tf0) * 1000)
        idx += 1

    for al in alerts.values():
        al.finish()
    score.finish(t)
    if fh:
        fh.close()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    if a.guided and guide_t0 is not None and not a.no_save:
        gt_rows = guide_gt(guide_t0, guide_el, sched)
        with open(out / "gt.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["behavior", "start_s", "end_s"])
            w.writeheader(); w.writerows(gt_rows)
        print("ground truth ->", out / "gt.csv")
    events = sorted((e for al in alerts.values() for e in al.events), key=lambda e: e["start_s"])
    if not a.no_save:
        with open(out / "alerts.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["behavior", "onset_s", "start_s", "end_s"])
            w.writeheader(); w.writerows(events)
    m = lambda v: round(float(np.mean(v)), 2) if v else None
    total_ms = float(np.sum(lat["frame"])) or 1.0
    summary = dict(source=a.source, hold=a.hold, grace=a.grace, smooth=a.smooth, min_conf=a.min_conf, adapt=a.adapt, phone_source=a.phone_source,
                   yolo_every=a.yolo_every, frames=idx, duration_s=round(t, 1),
                   t_valid_s=round(score.valid(t), 1), t_violation_s=round(score.viol, 1),
                   score=round(score.score(t), 1),
                   alerts={b: len(alerts[b].events) for b in BEHAVIORS},
                   suppressed_short={b: alerts[b].suppressed for b in BEHAVIORS},
                   latency_ms=dict(mediapipe=m(lat["mp"]), random_forest=m(lat["rf"]),
                                   yolo_per_run=m(lat["yolo"]), full_frame=m(lat["frame"])),
                   processing_fps=round(1000 * len(lat["frame"]) / total_ms, 1))
    print(json.dumps(summary, indent=2))
    if a.no_save:
        print("--no-save: no files were saved")
    else:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print("saved ->", out)


if __name__ == "__main__":
    main()