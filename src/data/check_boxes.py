import random, cv2
from pathlib import Path
random.seed(1)
imgs = random.sample(sorted(Path("data/phone_auto/train/images").glob("*.jpg")), 60)
tiles = []
for p in imgs:
    lb = Path("data/phone_auto/train/labels") / (p.stem + ".txt")
    if not lb.read_text().strip():
        continue
    im = cv2.imread(str(p)); h, w = im.shape[:2]
    for ln in lb.read_text().split("\n"):
        if ln.strip():
            _, x, y, bw, bh = map(float, ln.split())
            cv2.rectangle(im, (int((x-bw/2)*w), int((y-bh/2)*h)), (int((x+bw/2)*w), int((y+bh/2)*h)), (0,0,255), 3)
    tiles.append(cv2.resize(im, (320, 240)))
tiles = tiles[:20]
while len(tiles) % 5: tiles.append(tiles[0]*0)
rows = [cv2.hconcat(tiles[i:i+5]) for i in range(0, len(tiles), 5)]
cv2.imwrite("reports/autolabel_check.jpg", cv2.vconcat(rows))
print("saved reports/autolabel_check.jpg", len(tiles))