from pathlib import Path
from collections import Counter
import pandas as pd
import imagehash
from PIL import Image

ROOT = Path("data/roboflow/sbc")
SPLITS = {"train": "train", "val": "valid", "test": "test"}
NAMES = ['bowing_the_head', 'hand_raising', 'learning_over_the_table',
         'reading', 'using_phone', 'writing']
PAIRS = [("train", "val"), ("train", "test"), ("val", "test")]

rows = []
for s, d in SPLITS.items():
    for p in sorted((ROOT / d / "images").iterdir()):
        orig = p.name.split(".rf.")[0]
        rows.append(dict(split=s, path=p, orig=orig, group=orig[:4]))
df = pd.DataFrame(rows)

# 1) Same original image across multiple splits
print("== 1) same original in different splits ==")
origs = {s: set(g.orig) for s, g in df.groupby("split")}
ok = True
for a, b in PAIRS:
    n = len(origs[a] & origs[b])
    print(f"{a} vs {b}: {n}")
    ok &= (n == 0)

# 2) First 4 characters of filename (may indicate same video/session)
print("\n== 2) shared 4-char prefixes (possible same video) ==")
groups = {s: set(g.group) for s, g in df.groupby("split")}
for a, b in PAIRS:
    print(f"{a} vs {b}: {len(groups[a] & groups[b])} shared "
          f"(of {len(groups[a])} / {len(groups[b])})")
print("train prefixes sample:", sorted(groups["train"])[:15])

# 3) Near-duplicate images (perceptual hash), one copy per original image
print("\n== 3) near-duplicate images (phash distance <= 5) ==")
uniq = df.drop_duplicates(["split", "orig"])
H = {s: [(r.orig, imagehash.phash(Image.open(r.path)))
         for r in uniq[uniq.split == s].itertuples()] for s in SPLITS}
sus = []
for a, b in PAIRS:
    for oa, ha in H[a]:
        for ob, hb in H[b]:
            if ha - hb <= 5:
                sus.append((a, b, oa, ob, int(ha - hb)))
    print(f"{a} vs {b}: {sum(1 for x in sus if x[0]==a and x[1]==b)} suspicious pairs")
Path("reports").mkdir(exist_ok=True)
pd.DataFrame(sus, columns=["split_a", "split_b", "img_a", "img_b", "dist"]
             ).to_csv("reports/roboflow_near_duplicates.csv", index=False)

# Table of images and bounding boxes per class in each split
stat = {}
for s, d in SPLITS.items():
    cnt = Counter()
    for lf in (ROOT / d / "labels").glob("*.txt"):
        for line in lf.read_text().splitlines():
            if line.strip():
                cnt[int(line.split()[0])] += 1
    stat[s] = {NAMES[i]: cnt.get(i, 0) for i in range(len(NAMES))}
    stat[s]["_images"] = int((df.split == s).sum())
table = pd.DataFrame(stat)
print("\n== boxes per class (and images) ==")
print(table)
table.to_csv("reports/roboflow_split_stats.csv")

print("\nRESULT:", "no overlap (by name)" if ok else "OVERLAP FOUND by name",
      "| near-duplicates:", len(sus))