import random
import shutil
from collections import Counter
from pathlib import Path
from PIL import Image
from ultralytics import YOLOWorld

SEED = 42
CONF = 0.1
MIN_AREA = 0.003       # أصغر صندوق (نسبة من الصورة)
MAX_ASPECT = 2.5       # أقصى نسبة طول لعرض (يشيل القلم)
NEG_PER_FOLDER = 20    # صور سلبية لكل شخص لكل فولدر
SPLITS = {"train": {"p01", "p02", "p04", "p07"}, "val": {"p05"}}

WEBCAM = Path("data/webcam")
OUT = Path("data/phone_auto")
random.seed(SEED)

if OUT.exists():
    shutil.rmtree(OUT)
for s in SPLITS:
    (OUT / s / "images").mkdir(parents=True)
    (OUT / s / "labels").mkdir(parents=True)

def split_of(name):
    for s, people in SPLITS.items():
        if name[:3] in people:
            return s
    return None

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(["mobile phone"])

# 1) تعليم صور الموبايل (الـ 459 + الـ 91 اللي COCO فاتها)
imgs = sorted(WEBCAM.glob("phone/*.jpg")) + sorted(WEBCAM.glob("phone_skipped/*.jpg"))
stats = Counter()
for img in imgs:
    person = img.name[:3]
    stats[(person, "total")] += 1
    r = model.predict(str(img), conf=CONF, verbose=False)[0]
    w, h = Image.open(img).size
    lines = []
    for x, y, bw, bh in r.boxes.xywhn.tolist():
        if bw * bh < MIN_AREA:
            continue
        a = (bw * w) / (bh * h)
        if max(a, 1 / a) > MAX_ASPECT:
            continue
        lines.append(f"0 {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
    if not lines:
        stats[(person, "missed")] += 1
        continue
    stats[(person, "labeled")] += 1
    s = split_of(img.name)
    if s:
        shutil.copy(img, OUT / s / "images" / img.name)
        (OUT / s / "labels" / (img.stem + ".txt")).write_text("\n".join(lines) + "\n")

# 2) صور سلبية بملفات txt فاضية
neg = Counter()
for folder in ["focused", "looking_away", "head_down"]:
    by_person = {}
    for img in sorted((WEBCAM / folder).glob("*.jpg")):
        by_person.setdefault(img.name[:3], []).append(img)
    for person, files in by_person.items():
        s = split_of(person)
        if not s:
            continue
        for img in random.sample(files, min(NEG_PER_FOLDER, len(files))):
            shutil.copy(img, OUT / s / "images" / img.name)
            (OUT / s / "labels" / (img.stem + ".txt")).write_text("")
            neg[s] += 1

(OUT / "data.yaml").write_text(
    f"path: {OUT.resolve().as_posix()}\ntrain: train/images\nval: val/images\nnames:\n  0: using_phone\n"
)

print("\nشخص | total | labeled | missed")
for p in sorted({k[0] for k in stats}):
    print(p, stats[(p, "total")], stats[(p, "labeled")], stats[(p, "missed")])
print("negatives:", dict(neg))
for s in SPLITS:
    n = len(list((OUT / s / "images").glob("*.jpg")))
    print(s, "images:", n)