"""Evaluates YOLO (Module A) twice:

  python src/detection/eval_yolo.py test
      Each trained model (full_ft / frozen / no_aug) on split=test from the classroom dataset,
      once: mAP, Precision, and Recall overall and for using_phone alone
      -> reports/yolo_test_results.csv

  python src/detection/eval_yolo.py webcam
      Domain gap: the same models (and COCO cell phone) on your webcam images, at image level:
      "did it detect a phone in the image?" vs. image label (phone or other)
      -> reports/yolo_webcam_domain_gap.csv

Optional:  --weights name=path ...   --data data/yolo_blocks/data.yaml   --split test|val   --confs 0.25 0.4
Default weights: experiments/{full_ft,frozen,no_aug}/weights/best.pt (missing ones are skipped).
Note: split=test is run once per model in the report; do not select settings based on it.
"""
import argparse, glob, sys
from pathlib import Path
import numpy as np, pandas as pd

DEFAULT_W = {"full_ft": "experiments/full_ft/weights/best.pt",
             "frozen": "experiments/frozen/weights/best.pt",
             "no_aug": "experiments/no_aug/weights/best.pt"}
COCO_PHONE_ID = 67


def find_class(names, wanted):
    ids = [i for i, n in names.items() if n == wanted]
    return ids[0] if ids else None


# ---------------------------------------------------------------- 1) split=test on classroom dataset
def eval_split(weights, data, split):
    from ultralytics import YOLO
    rows = []
    for name, path in weights.items():
        if not Path(path).exists():
            print(f"Skipping {name}: {path} not found"); continue
        m = YOLO(path).val(data=data, split=split, plots=False, verbose=False, workers=0, batch=8)   # workers=0: avoids paging file error on Windows
        b = m.box
        row = dict(model=name, split=split, precision=round(float(b.mp), 3), recall=round(float(b.mr), 3),
                   mAP50=round(float(b.map50), 3), mAP50_95=round(float(b.map), 3))
        pid = find_class(m.names, "using_phone")
        if pid is not None and pid in list(b.ap_class_index):
            p, r, ap50, ap = b.class_result(list(b.ap_class_index).index(pid))
            row.update(phone_precision=round(float(p), 3), phone_recall=round(float(r), 3),
                       phone_mAP50=round(float(ap50), 3), phone_mAP50_95=round(float(ap), 3))
        rows.append(row)
        print(row)
    out = pd.DataFrame(rows)
    Path("reports").mkdir(exist_ok=True)
    out.to_csv("reports/yolo_test_results.csv", index=False)
    print("\n", out.to_string(index=False), "\nsaved -> reports/yolo_test_results.csv")


# ---------------------------------------------------------------- 2) Domain gap on webcam images
def image_level(detect, df, confs):
    """detect(filepath) -> list of (conf) for phone boxes in the image. Returns a table per conf."""
    scores = np.array([max(detect(p), default=0.0) for p in df.filepath])
    is_phone = (df.label == "phone").values
    rows = []
    for c in confs:
        pred = scores >= c
        tp, fp, fn = int((pred & is_phone).sum()), int((pred & ~is_phone).sum()), int((~pred & is_phone).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
        rows.append(dict(conf=c, phone_images=int(is_phone.sum()), other_images=int((~is_phone).sum()),
                         recall=round(rec, 3), false_positive_rate=round(fp / max((~is_phone).sum(), 1), 3),
                         precision=round(prec, 3), F1=round(f1, 3)))
    per_person = pd.DataFrame({"person": df.participant, "phone": is_phone,
                               "hit": scores >= confs[0]}).query("phone").groupby("person").hit.agg(["sum", "count"])
    return pd.DataFrame(rows), per_person


def make_detector(weights, class_id):
    from ultralytics import YOLO
    model = YOLO(weights)

    def detect(path):
        r = model.predict(path, imgsz=640, conf=0.05, verbose=False)[0]
        return [float(b.conf) for b in r.boxes if int(b.cls) == class_id]
    return detect, model


def eval_webcam(weights, confs):
    frames = []
    for f in sorted(glob.glob("data/splits/webcam_*.csv")):
        d = pd.read_csv(f)
        if {"filepath", "label", "participant"} <= set(d.columns):
            frames.append(d[["filepath", "label", "participant"]])
    df = pd.concat(frames).drop_duplicates("filepath").reset_index(drop=True)
    print(f"{len(df)} webcam images | phone: {(df.label == 'phone').sum()}")
    results = []
    for name, path in weights.items():
        if not Path(path).exists():
            print(f"Skipping {name}: {path} not found"); continue
        from ultralytics import YOLO
        pid = find_class(YOLO(path).names, "using_phone")
        if pid is None:
            print(f"Skipping {name}: no using_phone class"); continue
        detect, _ = make_detector(path, pid)
        tab, per = image_level(detect, df, confs)
        tab.insert(0, "model", f"{name} (using_phone)"); results.append(tab)
        print(f"\n== {name} (using_phone) ==\n{tab.to_string(index=False)}\nDetection rate on phone images per person (conf={confs[0]}):\n{per.to_string()}")
    detect, _ = make_detector("yolov8n.pt", COCO_PHONE_ID)
    tab, per = image_level(detect, df, confs)
    tab.insert(0, "model", "COCO yolov8n (cell phone)"); results.append(tab)
    print(f"\n== COCO yolov8n (cell phone) ==\n{tab.to_string(index=False)}\nDetection rate on phone images per person (conf={confs[0]}):\n{per.to_string()}")
    out = pd.concat(results)
    Path("reports").mkdir(exist_ok=True)
    out.to_csv("reports/yolo_webcam_domain_gap.csv", index=False)
    print("\nsaved -> reports/yolo_webcam_domain_gap.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "webcam"])
    ap.add_argument("--data", default="data/yolo_blocks/data.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--confs", type=float, nargs="+", default=[0.25, 0.4])
    ap.add_argument("--weights", nargs="*", default=[], help="name=path ...")
    a = ap.parse_args()
    w = dict(DEFAULT_W)
    if a.weights:
        w = dict(x.split("=", 1) for x in a.weights)
    if a.mode == "test":
        eval_split(w, a.data, a.split)
    else:
        eval_webcam(w, a.confs)