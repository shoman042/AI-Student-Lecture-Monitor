import sys
from pathlib import Path
from collections import defaultdict
import pandas as pd

ROOT = Path("data/roboflow/sbc")
FOLDERS = {"train": "train", "val": "valid", "test": "test"}   # Original split
PHONE_ID = 4                                                    # using_phone
# Usage: python split_roboflow_blocks.py [train_frac] [val_frac] [gap]
FR_TRAIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.70
FR_VAL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15      # Remainder = test
GAP = int(sys.argv[3]) if len(sys.argv) > 3 else 10             # Frames dropped at boundaries
print(f"train={FR_TRAIN} val={FR_VAL} test={1-FR_TRAIN-FR_VAL:.2f} gap={GAP}")

# All copies of each (video, frame) across all folders
frames = defaultdict(list)
for orig_split, d in FOLDERS.items():
    for p in sorted((ROOT / d / "images").iterdir()):
        o = p.name.split(".rf.")[0].split("_")[0]
        frames[(o[:4], int(o[4:]))].append((orig_split, p))

def phone_boxes(img_path):
    lf = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    if not lf.exists():
        return 0
    return sum(1 for l in lf.read_text().splitlines()
               if l.strip() and int(l.split()[0]) == PHONE_ID)

new = {"train": [], "val": [], "test": []}
dropped = 0
videos = sorted({v for v, _ in frames})
for v in videos:
    fr = sorted(f for vv, f in frames if vv == v)
    lo, hi = fr[0], fr[-1]
    span = hi - lo + 1
    b1 = lo + int(span * FR_TRAIN)
    b2 = b1 + GAP + int(span * FR_VAL)
    for f in fr:
        items = frames[(v, f)]
        if f < b1:
            new["train"] += [p for _, p in items]               # All copies
        elif b1 + GAP <= f < b2:
            clean = [p for s, p in items if s in ("val", "test")]
            new["val"].append((clean or [p for _, p in items])[0])   # Single copy
        elif f >= b2 + GAP:
            clean = [p for s, p in items if s in ("val", "test")]
            new["test"].append((clean or [p for _, p in items])[0])
        else:
            dropped += 1

Path("data/splits").mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(parents=True, exist_ok=True)
rows = []
for s, paths in new.items():
    Path(f"data/splits/roboflow_{s}.txt").write_text(
        "\n".join(str(p.resolve()) for p in paths))
    pv = defaultdict(int); iv = defaultdict(int)
    for p in paths:
        v = p.name[:4]
        iv[v] += 1
        pv[v] += phone_boxes(p)
    for v in videos:
        rows.append(dict(split=s, video=v, images=iv[v], phone_boxes=pv[v]))
stat = pd.DataFrame(rows)
print(stat.pivot(index="video", columns="split", values=["images", "phone_boxes"]))
tot = stat.groupby("split")[["images", "phone_boxes"]].sum()
print("\n== totals ==")
print(tot)
print("dropped (gap) frames:", dropped)
stat.to_csv("reports/roboflow_block_split_stats.csv", index=False)