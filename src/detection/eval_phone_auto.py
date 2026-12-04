import sys
from pathlib import Path
from ultralytics import YOLO

NEW = sys.argv[1]
WEBCAM = Path("data/webcam")
PEOPLE = ["p05", "p06"]
CONFS = [0.25, 0.40]

def files(person, folders):
    out = []
    for f in folders:
        out += sorted((WEBCAM / f).glob(f"{person}_*.jpg"))
    return [str(p) for p in out]

def detected(model, paths, conf, classes):
    n = 0
    for i in range(0, len(paths), 32):
        for r in model.predict(paths[i:i + 32], conf=conf, classes=classes, verbose=False):
            if len(r.boxes) > 0:
                n += 1
    return n

coco, new = YOLO("yolov8n.pt"), YOLO(NEW)
models = (("COCO", coco, [67]), ("phone_auto", new, None))

print("person | conf | model | phone: detected/total (rate) | negatives: false/total (rate)")
tot = {}
for person in PEOPLE:
    pos = files(person, ["phone", "phone_skipped"])
    neg = files(person, ["focused", "looking_away", "head_down"])
    for conf in CONFS:
        for name, m, cls in models:
            d = detected(m, pos, conf, cls)
            f = detected(m, neg, conf, cls)
            print(f"{person} | {conf} | {name:10s} | {d}/{len(pos)} ({d/len(pos):.3f}) | {f}/{len(neg)} ({f/len(neg):.3f})")
            t = tot.setdefault((conf, name), [0, 0, 0, 0])
            t[0] += d; t[1] += len(pos); t[2] += f; t[3] += len(neg)

print("\nمجموع p05 + p06")
for (conf, name), t in sorted(tot.items()):
    print(f"conf={conf} {name:10s} | detection {t[0]}/{t[1]} ({t[0]/t[1]:.3f}) | false {t[2]}/{t[3]} ({t[2]/t[3]:.3f})")