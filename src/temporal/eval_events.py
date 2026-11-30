"""Event-level evaluation: compares pipeline alerts against manually recorded ground-truth events.

Ground-truth file gt.csv (timestamps in seconds as shown by t= in annotated.mp4 or in frames.csv):
    behavior,start_s,end_s
    head_down,38,48
    looking_away,53,63
    looking_away,68,78
    phone,83,93
behavior is one of: looking_away / head_down / phone
(Behaviors that should not trigger an alert, such as holding a pen, should not be written;
any alert on them will be counted as a false alarm.)

Run from project root:
    python src/temporal/eval_events.py reports/pipeline/live__stress gt.csv [alerts_replay.csv]

Outputs: For each behavior: ground-truth events, how many were detected, precision and recall,
mean delay, and false alarms per 10 minutes.
Delay = alert start time - ground-truth event start time (includes --hold seconds by design).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

folder, gt_path = Path(sys.argv[1]), Path(sys.argv[2])
alerts_file = folder / (sys.argv[3] if len(sys.argv) > 3 else "alerts.csv")      # Alerts file (default alerts.csv)
if not alerts_file.exists():
    sys.exit(f"File not found: {alerts_file}  (if this is alerts_replay.csv, run replay_alerts.py first)")
al = pd.read_csv(alerts_file)
gt = pd.read_csv(gt_path)
summ = json.loads((folder / "summary.json").read_text())
minutes = max(summ["t_valid_s"], 1e-6) / 60.0

def overlap(a0, a1, b0, b1):
    return a0 <= b1 and b0 <= a1

rows, fa_list = [], []
for beh in ["looking_away", "head_down", "phone"]:
    g = gt[gt.behavior == beh]
    a = al[al.behavior == beh]
    detected, delays, in_time = 0, [], 0
    for _, e in g.iterrows():
        m = a[[overlap(r.onset_s, r.end_s, e.start_s, e.end_s) for r in a.itertuples()]]
        if len(m):
            detected += 1
            delays.append(float(m.start_s.min() - e.start_s))
            if m.start_s.min() <= e.end_s:
                in_time += 1          # Alert triggered while event was still active (not after it ended)
    fa = a[[not any(overlap(r.onset_s, r.end_s, e.start_s, e.end_s) for e in g.itertuples())
            for r in a.itertuples()]]
    for r in fa.itertuples():
        fa_list.append((beh, r.start_s, r.end_s))
    tp_alerts = len(a) - len(fa)
    rows.append(dict(behavior=beh, gt_events=len(g), detected=detected, in_time=in_time,
                     recall=round(detected / len(g), 2) if len(g) else None,
                     alerts=len(a), false_alarms=len(fa),
                     precision=round(tp_alerts / len(a), 2) if len(a) else None,
                     mean_delay_s=round(float(np.mean(delays)), 1) if delays else None,
                     fa_per_10min=round(len(fa) / minutes * 10, 1)))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
print(f"\nValid session duration: {summ['t_valid_s']}s | Actual score: {summ['score']}")
if fa_list:
    print("\nFalse alarms (behavior, start, end):")
    for b, s, e in fa_list:
        print(f"  {b:12s} {s:6.1f}s -> {e:6.1f}s")
out.to_csv(folder / "event_eval.csv", index=False)
print("saved ->", folder / "event_eval.csv")