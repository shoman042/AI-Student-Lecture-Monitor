from pathlib import Path
import numpy as np

MIN_GAP = 5          
lists = {}
for s in ["train", "val", "test"]:
    paths = Path(f"data/splits/roboflow_{s}.txt").read_text().splitlines()
    fr = set()
    for p in paths:
        o = Path(p).name.split(".rf.")[0].split("_")[0]
        fr.add((o[:4], int(o[4:])))
    lists[s] = fr
    print(f"{s}: {len(paths)} images, {len(fr)} unique frames")

ok = True
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    shared = lists[a] & lists[b]
    gaps = []
    for v, f in lists[b]:
        t = [x for vv, x in lists[a] if vv == v]
        gaps.append(min(abs(np.array(t) - f)))
    mg = min(gaps)
    print(f"{a} vs {b}: shared frames={len(shared)} | min frame gap={mg}")
    ok &= (len(shared) == 0 and mg >= MIN_GAP)
print("\nRESULT:", "no overlap" if ok else "LEAKAGE FOUND")
