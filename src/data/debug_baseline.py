from pathlib import Path
from collections import Counter
import cv2, numpy as np
from ultralytics import YOLO

IMG = Path("data/baseline_coco/images")
LAB = Path("data/baseline_coco/labels")
OUT = Path("reports/baseline_debug"); OUT.mkdir(parents=True, exist_ok=True)
model = YOLO("yolov8n.pt")

def gt_boxes(p, w, h):
    f = LAB / (p.stem + ".txt"); out = []
    if f.exists():
        for l in f.read_text().splitlines():
            if l.strip():
                _, x, y, bw, bh = map(float, l.split()[:5])
                out.append([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
    return np.array(out).reshape(-1, 4)

def iou(b, arr):
    if len(arr) == 0: return np.zeros(0)
    x1 = np.maximum(b[0], arr[:, 0]); y1 = np.maximum(b[1], arr[:, 1])
    x2 = np.minimum(b[2], arr[:, 2]); y2 = np.minimum(b[3], arr[:, 3])
    inter = np.clip(x2-x1, 0, None) * np.clip(y2-y1, 0, None)
    a = (b[2]-b[0])*(b[3]-b[1]); c = (arr[:, 2]-arr[:, 0])*(arr[:, 3]-arr[:, 1])
    return inter / (a + c - inter + 1e-9)

sizes, ws, hs, best67, best_any, match_cls = set(), [], [], [], [], Counter()
n67, n67_025, saved = 0, 0, 0
for p in sorted(IMG.iterdir()):
    im = cv2.imread(str(p)); h, w = im.shape[:2]; sizes.add((w, h))
    g = gt_boxes(p, w, h)
    r = model.predict(im, conf=0.001, imgsz=640, verbose=False)[0]
    xyxy = r.boxes.xyxy.cpu().numpy(); cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy()
    m67 = cls == 67
    n67 += int(m67.sum()); n67_025 += int((m67 & (conf >= 0.25)).sum())
    for b in g:
        ws.append(b[2]-b[0]); hs.append(b[3]-b[1])
        best67.append(iou(b, xyxy[m67]).max() if m67.any() else 0)
        ia = iou(b, xyxy)
        best_any.append(ia.max() if len(ia) else 0)
        for j in np.where(ia >= 0.5)[0]:
            match_cls[model.names[cls[j]]] += 1
    if len(g) and saved < 8:
        for b in g.astype(int):
            cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 2)
        for b, c in zip(xyxy[m67][:10].astype(int), conf[m67][:10]):
            cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 1)
        cv2.imwrite(str(OUT / p.name), im); saved += 1

ws, hs = np.array(ws), np.array(hs)
b67, ba = np.array(best67), np.array(best_any)
print("image sizes:", sizes)
print(f"GT boxes: {len(ws)} | median size (px): {np.median(ws):.0f} x {np.median(hs):.0f}"
      f" | smaller than 32x32: {(ws*hs < 32*32).mean():.0%}")
print(f"cell-phone predictions (conf>=0.001): {n67} | (conf>=0.25): {n67_025}")
for t in [0.5, 0.3, 0.1]:
    print(f"GT matched by a cell-phone pred with IoU>={t}: {(b67>=t).mean():.0%}"
          f"   | by ANY class: {(ba>=t).mean():.0%}")
print("classes that overlap GT at IoU>=0.5:", match_cls.most_common(8))
print("debug images saved to", OUT)
