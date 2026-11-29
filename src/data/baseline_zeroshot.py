import shutil
from pathlib import Path
import pandas as pd
import yaml
from ultralytics import YOLO

PHONE_ID = 4        # using_phone dataset
COCO_PHONE = 67     # cell phone COCO
OUT = Path("data/baseline_coco")

def build():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    paths = Path("data/splits/roboflow_test.txt").read_text().splitlines()
    n_box = 0
    for p in map(Path, paths):
        shutil.copy(p, OUT / "images" / p.name)
        lf = p.parent.parent / "labels" / (p.stem + ".txt")
        out = []
        if lf.exists():
            for l in lf.read_text().splitlines():
                parts = l.split()
                if parts and int(parts[0]) == PHONE_ID:
                    out.append(" ".join([str(COCO_PHONE)] + parts[1:]))
        n_box += len(out)
        (OUT / "labels" / (p.stem + ".txt")).write_text("\n".join(out))
    print(f"test images: {len(paths)} | phone boxes: {n_box}")

if __name__ == "__main__":
    build()
    model = YOLO("yolov8n.pt")
    img_dir = str((OUT / "images").resolve())
    cfg = {"path": str(OUT.resolve()), "train": img_dir, "val": img_dir,
           "test": img_dir, "names": model.names}
    yaml_path = OUT / "phone_coco.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg))

    m = model.val(data=str(yaml_path), split="test", imgsz=640, workers=0,
                  project="runs", name="baseline_zeroshot", exist_ok=True)
    idx = list(m.box.ap_class_index).index(COCO_PHONE)
    p, r, ap50, ap = m.box.class_result(idx)
    res = pd.DataFrame([dict(model="yolov8n zero-shot (COCO)", split="test",
                             cls="cell phone (67)", precision=round(float(p), 3),
                             recall=round(float(r), 3), mAP50=round(float(ap50), 3),
                             mAP50_95=round(float(ap), 3))])
    Path("reports").mkdir(exist_ok=True)
    res.to_csv("reports/baseline_zeroshot.csv", index=False)
    print("\n", res.to_string(index=False))
