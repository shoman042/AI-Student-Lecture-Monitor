import shutil
from pathlib import Path
from collections import Counter

NAMES = ['bowing_the_head', 'hand_raising', 'learning_over_the_table',
         'reading', 'using_phone', 'writing']
OUT = Path("data/yolo_blocks")

for split in ["train", "val", "test"]:
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    paths = Path(f"data/splits/roboflow_{split}.txt").read_text().splitlines()
    cnt = Counter()
    for p in map(Path, paths):
        shutil.copy(p, OUT / split / "images" / p.name)
        lf = p.parent.parent / "labels" / (p.stem + ".txt")
        txt = lf.read_text() if lf.exists() else ""
        (OUT / split / "labels" / (p.stem + ".txt")).write_text(txt)
        for l in txt.splitlines():
            if l.strip():
                cnt[int(l.split()[0])] += 1
    print(f"{split}: {len(paths)} images | using_phone boxes: {cnt[4]} | all boxes: {sum(cnt.values())}")

yaml_text = "train: train/images\nval: val/images\ntest: test/images\n\nnc: 6\nnames:\n"
yaml_text += "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
(OUT / "data.yaml").write_text(yaml_text)

shutil.make_archive("data/yolo_blocks", "zip", OUT)
print("\nzip ready: data/yolo_blocks.zip")
