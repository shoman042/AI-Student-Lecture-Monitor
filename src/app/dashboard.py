"""Streamlit dashboard for AI Student Lecture Monitor: live video + state + alerts + counters
+ Attention Score + end-of-session report.
Video is processed locally on your machine, and nothing is saved unless you click a download
button in the report.

Run from project root:   streamlit run src/app/dashboard.py
"""
import json, sys, time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "temporal"))
from engine import Monitor, LABELS   # noqa: E402

MODELS = {"Residual gaze features (recommended)": "experiments/gaze_clf3_resid.joblib",
          "Calibrated features (older)": "experiments/gaze_clf3_calib.joblib"}

# Phone detector choices: (weights, class id in that model, label)
PHONE_MODELS = {
    "COCO pretrained (not fine-tuned by us)": ("yolov8n.pt", 67, "cell phone"),
    "Our fine-tuned webcam model (phone_auto)": ("experiments/phone_auto/weights/best.pt", 0, "phone"),
}

st.set_page_config(page_title="AI Student Lecture Monitor", layout="wide")
S = st.session_state


@st.cache_resource(show_spinner="Loading models...")
def load_models(gaze_path, phone_weights, phone_cls, phone_label, yolo_every, conf):
    from pipeline import GazeModule, PhoneDetector
    gaze = GazeModule(gaze_path, static=True)
    det = PhoneDetector(phone_weights, yolo_every, phone_cls, phone_label, conf, 0.003, 2.5)
    return gaze, det


def show_image(ph, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    try:
        ph.image(rgb, channels="RGB", width="stretch")            # Modern Streamlit
    except TypeError:
        try:
            ph.image(rgb, channels="RGB", use_container_width=True)
        except TypeError:                                         # Older version
            ph.image(rgb, channels="RGB", use_column_width=True)


# ---------------------------------------------------------------- UI
st.title("AI Student Lecture Monitor")
st.caption("Video is processed locally on this computer. Nothing is saved unless you press a download button.")

with st.sidebar:
    st.header("Session")
    run = st.checkbox("Start session", key="run")
    recal = st.button("Recalibrate", help="Use when your position changed or someone else sits in front of the camera.")
    st.header("Settings")
    cam = st.number_input("Camera index", 0, 5, 0)
    model_name = st.selectbox("Module B model", list(MODELS))
    phone_name = st.selectbox("Phone detector (Module A)", list(PHONE_MODELS),
                              help="Changing this takes effect the next time you start a session.")
    hold = st.slider("Raise an alert after (seconds)", 1.0, 6.0, 3.0, 0.5)
    smooth = st.slider("Smoothing window (seconds)", 0.0, 2.0, 0.8, 0.1)
    min_conf = st.slider("Confidence needed for a distraction", 0.30, 0.90, 0.55, 0.05)
    calib_s = st.slider("Calibration length (seconds)", 3.0, 12.0, 3.0, 1.0)
    phone_conf = st.slider("Phone detection confidence", 0.20, 0.80, 0.40, 0.05)
    yolo_every = st.slider("Run phone detector every N frames", 1, 6, 3)

left, right = st.columns([3, 2])
video_ph = left.empty()
with right:
    st.subheader("Attention score")
    score_ph = st.empty()
    st.subheader("Now")
    state_ph = st.empty()
    alert_ph = st.empty()
    calib_ph = st.empty()
    note_ph = st.empty()
    st.subheader("Alerts this session")
    cnt_ph = st.empty()

# ---------------------------------------------------------------- Start / End Session
if run and not S.get("active"):
    pw, pc, pl = PHONE_MODELS[phone_name]
    if not Path(pw).exists() and pw != "yolov8n.pt":
        st.error(f"Weights not found: {pw}")
        st.stop()
    gaze, det = load_models(MODELS[model_name], pw, pc, pl, int(yolo_every), float(phone_conf))
    cap = cv2.VideoCapture(int(cam))
    if not cap.isOpened():
        st.error(f"Cannot open camera {int(cam)}. Close other programs that use it, or try another index.")
    else:
        S.cap, S.t0, S.active, S.report = cap, time.perf_counter(), True, None
        S.monitor = Monitor(gaze, [det], hold=hold, smooth=smooth, min_conf=min_conf, calib_seconds=calib_s)
elif (not run) and S.get("active"):
    S.active = False
    if S.get("cap") is not None:
        S.cap.release()
        S.cap = None
    S.report = S.monitor.report()

if S.get("active"):
    S.monitor.set_params(hold=hold, smooth=smooth, min_conf=min_conf, calib_seconds=calib_s)
    if recal:
        S.monitor.start_calibration()

# ---------------------------------------------------------------- Live Loop
if run and S.get("active"):
    n = 0
    while True:
        ok, frame = S.cap.read()
        if not ok:
            st.error("The camera stopped sending frames.")
            break
        frame = cv2.flip(frame, 1)
        st_ = S.monitor.process(frame, time.perf_counter() - S.t0)
        show_image(video_ph, S.monitor.annotate(frame, st_))
        n += 1
        if n % 4:                                    # Update side panel ~4 times/sec for performance
            continue
        if st_["phase"] == "calibrating":
            calib_ph.progress(float(st_["frac"]))
            state_ph.info("Calibrating: look at the screen center and stay still.")
            note_ph.warning(st_["note"]) if st_["note"] else note_ph.empty()
        else:
            calib_ph.empty()
            score_ph.metric("Attention score", f"{st_['score']:.0f}%")
            label = LABELS[st_["state"]] + ("" if st_["face"] else " (no face found)")
            (state_ph.success if st_["state"] == "focused" else state_ph.warning)(label)
            if st_["active"]:
                alert_ph.error("ALERT: " + ", ".join(LABELS[b] for b in st_["active"]))
            else:
                alert_ph.success("No active alerts")
            note_ph.warning(S.monitor.cal_note) if S.monitor.cal_note else note_ph.empty()
            c = st_["counts"]
            cnt_ph.markdown(f"- Looking away: **{c['looking_away']}**\n- Head down: **{c['head_down']}**\n- Phone: **{c['phone']}**")

# ---------------------------------------------------------------- Session Report
if not S.get("active") and S.get("report"):
    rep = S.report
    s = rep["summary"]
    st.divider()
    st.header("Session report")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Attention score", f"{s['attention_score']:.0f}%")
    m2.metric("Session length", f"{s['duration_s']:.0f} s")
    m3.metric("Time in alert", f"{s['violation_s']:.0f} s")
    m4.metric("Alerts", sum(s["alerts"].values()))
    st.write(f"Looking away: {s['alerts']['looking_away']}, head down: {s['alerts']['head_down']}, phone: {s['alerts']['phone']}")
    if rep["events"]:
        df = pd.DataFrame(rep["events"])
        try:
            st.dataframe(df, width="stretch")
        except TypeError:
            st.dataframe(df, use_container_width=True)
        st.download_button("Download events (CSV)", df.to_csv(index=False), "session_events.csv", "text/csv")
    else:
        st.info("No alerts were raised in this session.")
    st.download_button("Download summary (JSON)", json.dumps(s, indent=2), "session_summary.json", "application/json")