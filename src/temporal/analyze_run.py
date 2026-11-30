"""Analyzes a session recorded by the pipeline: prints state distribution and each alert that occurred
(its timing, average probabilities, and angles during it) to tell if it was valid or a false alarm and why.

Run from project root (folder name = what the pipeline prints on the last line 'saved ->'):
    python src/temporal/analyze_run.py reports/pipeline/live__focus
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/pipeline/live__focus")
fr = pd.read_csv(folder / "frames.csv")
al = pd.read_csv(folder / "alerts.csv")
summ = json.loads((folder / "summary.json").read_text())

print(f"== {folder} ==")
print(f"Session duration (after calibration): {fr.t_s.max() - fr.t_s.min():.1f}s | frames={len(fr)} | "
      f"face detected={fr.face.mean():.2%} | score={summ['score']}")
print("\nState distribution:")
print(fr.state.value_counts(normalize=True).round(3).to_string())
print("\nCalibrated values (pitch/abs_yaw/iris_dev) across all frames:")
print(fr[["pitch", "abs_yaw", "iris_dev"]].describe().round(2).to_string())

print(f"\nNumber of alerts: {len(al)}")
for _, e in al.iterrows():
    w = fr[(fr.t_s >= e.onset_s) & (fr.t_s <= e.end_s)]
    msg = (f"- {e.behavior:12s} {e.start_s:6.1f}s -> {e.end_s:6.1f}s ({e.end_s - e.start_s:4.1f}s) | "
           f"face={w.face.mean():.0%} pitch={w.pitch.mean():6.1f} abs_yaw={w.abs_yaw.mean():5.1f} "
           f"iris_dev={w.iris_dev.mean():.3f} | p_focused={w.p_focused.mean():.2f} "
           f"p_head_down={w.p_head_down.mean():.2f} p_looking_away={w.p_looking_away.mean():.2f}")
    if e.behavior == "phone":
        msg += f" | det_conf={w.det_conf.mean():.2f} frames_with_box={w.det_phone.mean():.0%}"
    print(msg)
print("\nSuppressed short alerts:", summ.get("suppressed_short"))