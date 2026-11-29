from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("data/roboflow/sbc")
rows = []
for s, d in {"train": "train", "val": "valid", "test": "test"}.items():
    for p in (ROOT / d / "images").iterdir():
        o = p.name.split(".rf.")[0].split("_")[0]      
        rows.append((s, o[:4], int(o[4:])))
df = pd.DataFrame(rows, columns=["split", "video", "frame"]).drop_duplicates()

print("== frames per video/split ==")
print(df.groupby(["video", "split"]).frame.agg(["count", "min", "max"]))

tr = df[df.split == "train"]
print("\n== distance to nearest TRAIN frame (same video) ==")
for s in ["val", "test"]:
    gaps = []
    for r in df[df.split == s].itertuples():
        t = tr[tr.video == r.video].frame.values
        gaps.append(np.abs(t - r.frame).min())
    g = np.array(gaps)
    print(f"{s}: median={np.median(g):.0f} | gap<=2: {(g <= 2).mean():.1%} "
          f"| gap<=10: {(g <= 10).mean():.1%} | max={g.max()}")
