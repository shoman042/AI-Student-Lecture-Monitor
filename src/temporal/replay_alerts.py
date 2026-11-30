"""Recomputes alerts from frames.csv for a recorded session under any settings (hold / grace / duty),
without re-recording.
Useful for: (1) applying new alert logic to older sessions, (2) ablations on --hold (2, 3, 4, 5 seconds).

Run from project root:
    python src/temporal/replay_alerts.py reports/pipeline/live__g_resid --hold 3
    python src/temporal/eval_events.py reports/pipeline/live__g_resid reports/pipeline/live__g_resid/gt.csv alerts_replay.csv
Options: --hold 3.0  --grace 0.5  --duty 0.7  --out alerts_replay.csv
Note: frames.csv already has the post-smoothing and post---min-conf state, so only the temporal alert logic changes here.
"""
import argparse, csv, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import Alert, BEHAVIORS

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--hold", type=float, default=3.0)
ap.add_argument("--grace", type=float, default=0.5)
ap.add_argument("--duty", type=float, default=0.7)
ap.add_argument("--out", default="alerts_replay.csv")
a = ap.parse_args()

run = Path(a.run)
fr = pd.read_csv(run / "frames.csv")
alerts = {b: Alert(b, a.hold, a.grace, a.duty) for b in BEHAVIORS}
for r in fr.itertuples():
    flags = {"looking_away": r.state == "looking_away", "head_down": r.state == "head_down",
             "phone": bool(r.det_phone)}
    for b in BEHAVIORS:
        alerts[b].update(flags[b], r.t_s)
for al in alerts.values():
    al.finish()
events = sorted((e for al in alerts.values() for e in al.events), key=lambda e: e["start_s"])
with open(run / a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["behavior", "onset_s", "start_s", "end_s"])
    w.writeheader(); w.writerows(events)
print(f"hold={a.hold} grace={a.grace} duty={a.duty} -> {len(events)} alerts | "
      + " ".join(f"{b}={len(alerts[b].events)} (short ignored: {alerts[b].suppressed})" for b in BEHAVIORS))
for e in events:
    print(f"  {e['behavior']:12s} {e['start_s']:6.1f}s -> {e['end_s']:6.1f}s")
print("saved ->", run / a.out)