"""Ablation on --hold from recorded sessions (without re-recording): recomputes alerts from frames.csv
across multiple hold values, compares them against gt.csv, and prints per session: false alarm count,
recall, and mean delay.

Run from project root (any number of sessions):
    python src/temporal/hold_sweep.py reports/pipeline/live__m1_old reports/pipeline/live__m1_resid reports/pipeline/live__g_old reports/pipeline/live__g_resid
Optional:  --holds 1 1.5 2 3 4 5   --grace 0.5   --duty 0.7
Empty gt.csv (motion only) = any alert is a false alarm. Output is also saved in reports/hold_sweep.csv
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import Alert, BEHAVIORS

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--holds", type=float, nargs="+", default=[1, 1.5, 2, 3, 4, 5])
ap.add_argument("--grace", type=float, default=0.5)
ap.add_argument("--duty", type=float, default=0.7)
a = ap.parse_args()

def overlap(a0, a1, b0, b1):
    return a0 <= b1 and b0 <= a1

def replay(fr, hold):
    al = {b: Alert(b, hold, a.grace, a.duty) for b in BEHAVIORS}
    for r in fr.itertuples():
        fl = {"looking_away": r.state == "looking_away", "head_down": r.state == "head_down",
              "phone": bool(r.det_phone)}
        for b in BEHAVIORS:
            al[b].update(fl[b], r.t_s)
    for x in al.values():
        x.finish()
    return [e for x in al.values() for e in x.events], {b: al[b].suppressed for b in BEHAVIORS}

rows = []
for run in a.runs:
    run = Path(run)
    fr = pd.read_csv(run / "frames.csv")
    gt = pd.read_csv(run / "gt.csv") if (run / "gt.csv").exists() else pd.DataFrame(columns=["behavior", "start_s", "end_s"])
    minutes = json.loads((run / "summary.json").read_text())["t_valid_s"] / 60.0
    for hold in a.holds:
        ev, supp = replay(fr, hold)
        detected, delays, fa, in_time = 0, [], 0, 0
        for g in gt.itertuples():
            m = [e for e in ev if e["behavior"] == g.behavior and overlap(e["onset_s"], e["end_s"], g.start_s, g.end_s)]
            if m:
                detected += 1
                delays.append(min(e["start_s"] for e in m) - g.start_s)
                if min(e["start_s"] for e in m) <= g.end_s:
                    in_time += 1
        for e in ev:
            if not any(g.behavior == e["behavior"] and overlap(e["onset_s"], e["end_s"], g.start_s, g.end_s)
                       for g in gt.itertuples()):
                fa += 1
        rows.append(dict(run=run.name.replace("live__", ""), hold=hold, gt=len(gt), detected=detected, in_time=in_time,
                         false_alarms=fa, fa_per_10min=round(fa / max(minutes, 1e-6) * 10, 1),
                         mean_delay_s=round(float(np.mean(delays)), 1) if delays else None))
out = pd.DataFrame(rows)
for r, g in out.groupby("run", sort=False):
    print(f"\n== {r} ==")
    print(g.drop(columns="run").to_string(index=False))
Path("reports").mkdir(exist_ok=True)
out.to_csv("reports/hold_sweep.csv", index=False)
print("\nsaved -> reports/hold_sweep.csv")