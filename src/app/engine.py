"""Headless monitoring logic (for the dashboard): calibration + Module B + YOLO for phone
+ smoothing + alerts + Attention Score.
Same logic as live_test.py/pipeline.py but in a single class: Monitor.process(frame, t)
returns the frame state, and Monitor.annotate draws on it.
Does not save anything; report() returns the session summary in memory only.
"""
import sys, time
from collections import deque
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "temporal"))
from pipeline import Alert, ScoreTracker, BEHAVIORS, GazeModule   # noqa: E402

CLASSES = ["focused", "head_down", "looking_away"]
LABELS = {"focused": "Focused", "head_down": "Head down", "looking_away": "Looking away", "phone": "Phone"}


class Monitor:
    def __init__(self, gaze, dets, hold=3.0, grace=0.5, smooth=0.8, min_conf=0.55,
                 calib_seconds=3.0, use_calibration=True):
        self.gaze, self.dets = gaze, dets
        self.hold, self.grace, self.smooth, self.min_conf = hold, grace, smooth, min_conf
        self.calib_seconds, self.use_calibration = calib_seconds, use_calibration
        self.alerts = {b: Alert(b, hold, grace) for b in BEHAVIORS}
        self.score = ScoreTracker()
        self.smooth_buf = deque()
        self.idx, self.t, self.run_t0 = 0, 0.0, None
        self.calibrating, self.cal_start, self.calib_buf, self.cal_tries = False, None, [], 0
        self.cal_note = ""
        self.state, self.probs, self.boxes, self.active = "focused", {c: 0.0 for c in CLASSES}, [], []
        self._report = None
        if use_calibration:
            self.start_calibration()

    # ------------------------------------------------------------ Runtime settings
    def set_params(self, hold=None, smooth=None, min_conf=None, calib_seconds=None):
        if hold is not None:
            self.hold = hold
            for al in self.alerts.values():
                al.hold = hold
        if smooth is not None:
            self.smooth = smooth
        if min_conf is not None:
            self.min_conf = min_conf
        if calib_seconds is not None:
            self.calib_seconds = calib_seconds

    def start_calibration(self):
        for al in self.alerts.values():          # Close any active alert before calibration
            al.finish()
        self.gaze.set_baseline(None)
        self.calibrating, self.cal_start, self.calib_buf, self.cal_tries = True, None, [], 0
        self.cal_note = ""
        self.smooth_buf.clear()

    # ------------------------------------------------------------ Frame processing
    def process(self, frame, t):
        self.t = t
        face, state, probs, row, _, _ = self.gaze.predict(frame)
        self.idx += 1
        if self.calibrating:
            return self._calibration_step(t, face)

        self.smooth_buf.append((t, probs))
        while self.smooth_buf and t - self.smooth_buf[0][0] > self.smooth:
            self.smooth_buf.popleft()
        probs = {c: float(np.mean([p.get(c, 0.0) for _, p in self.smooth_buf])) for c in CLASSES}
        state = max(probs, key=probs.get)
        if state != "focused" and probs[state] < self.min_conf:
            state = "focused"

        boxes = []
        for d in self.dets:
            bx, _ = d.step(frame, self.idx)
            boxes += bx
        flags = {"looking_away": state == "looking_away", "head_down": state == "head_down",
                 "phone": len(boxes) > 0}
        self.active = [b for b in BEHAVIORS if self.alerts[b].update(flags[b], t)]
        self.score.update(t, bool(self.active), face)
        self.state, self.probs, self.boxes = state, probs, boxes
        return dict(phase="running", face=bool(face), state=state, probs=probs, boxes=boxes,
                    active=list(self.active), score=self.score.score(t), counts=self.counts(),
                    elapsed=t - self.run_t0 if self.run_t0 is not None else 0.0)

    def _calibration_step(self, t, face):
        if self.cal_start is None:
            self.cal_start = t
        if self.gaze.last_raw is not None:
            self.calib_buf.append([self.gaze.last_raw[k] for k in GazeModule.BKEYS])
        left = self.calib_seconds - (t - self.cal_start)
        if left <= 0:
            arr = np.array(self.calib_buf) if self.calib_buf else np.zeros((0, len(GazeModule.BKEYS)))
            if len(arr) >= 10:
                med = np.median(arr, axis=0)
                sd = 1.4826 * np.median(np.abs(arr - med), axis=0)
                stable = sd[0] <= 6 and sd[1] <= 8 and sd[2] <= 0.07 and sd[3] <= 0.07
                self.cal_tries += 1
                if stable or self.cal_tries >= 3:
                    self.gaze.set_baseline(med)
                    self.calibrating = False
                    if self.run_t0 is None:
                        self.run_t0 = t
                    self.cal_note = "" if stable else "Calibration was not very stable; press Recalibrate and stay still."
                else:
                    self.cal_note = "Too much movement during calibration, repeating. Stay still and look at the screen center."
                    self.cal_start, self.calib_buf = t, []
            else:
                self.cal_note = "Face not found long enough, repeating."
                self.cal_start, self.calib_buf = t, []
        frac = min(max((t - self.cal_start) / self.calib_seconds, 0.0), 1.0) if self.cal_start is not None else 0.0
        return dict(phase="calibrating", face=bool(face), left=max(left, 0.0), frac=frac, note=self.cal_note)

    # ------------------------------------------------------------ Helpers
    def counts(self):
        return {b: len(self.alerts[b].events) + (1 if self.alerts[b].active else 0) for b in BEHAVIORS}

    def annotate(self, frame, st):
        import cv2
        vis = frame.copy()
        if st["phase"] == "calibrating":
            cv2.putText(vis, "CALIBRATING: look at the screen center, stay still", (10, 30), 0, 0.8, (0, 255, 255), 2)
            cv2.putText(vis, f"{st['left']:.1f}s  face={int(st['face'])}", (10, 62), 0, 0.8, (0, 255, 255), 2)
            return vis
        for (x1, y1, x2, y2, c, lab) in st["boxes"]:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"{lab} {c:.2f}", (x1, max(15, y1 - 5)), 0, 0.6, (0, 0, 255), 2)
        cv2.putText(vis, f"{LABELS[st['state']]} ({st['probs'][st['state']]:.2f})", (10, 28), 0, 0.8, (0, 255, 0), 2)
        for i, b in enumerate(st["active"]):
            cv2.putText(vis, f"ALERT: {LABELS[b]}", (10, 62 + 30 * i), 0, 0.9, (0, 0, 255), 3)
        return vis

    def report(self):
        """Session summary (in memory only). Closes active alerts, so call once at end of session."""
        if self._report is not None:
            return self._report
        for al in self.alerts.values():
            al.finish()
        self.score.finish(self.t)
        t0 = self.run_t0 or 0.0
        events = sorted((dict(behavior=e["behavior"], start_s=round(e["start_s"] - t0, 1),
                              end_s=round(e["end_s"] - t0, 1))
                         for al in self.alerts.values() for e in al.events), key=lambda e: e["start_s"])
        summary = dict(duration_s=round(max(self.t - t0, 0.0), 1),
                       valid_s=round(self.score.valid(self.t), 1),
                       violation_s=round(self.score.viol, 1),
                       attention_score=round(self.score.score(self.t), 1),
                       alerts={b: len(self.alerts[b].events) for b in BEHAVIORS},
                       settings=dict(hold=self.hold, smooth=self.smooth, min_conf=self.min_conf))
        self._report = dict(summary=summary, events=events)
        return self._report