
import cv2
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/webcam")

labels = [
    "focused",
    "looking_away",
    "head_down",
    "phone"
]

records = []
corrupted = []

for label in labels:
    folder = DATA_DIR / label

    if not folder.exists():
        print(f"[WARNING] Missing folder: {label}")
        continue

    for img_path in folder.glob("*.jpg"):
        image = cv2.imread(str(img_path))

        if image is None:
            corrupted.append(str(img_path))
            continue

        participant = img_path.stem.split("_")[0]

        records.append({
            "filename": img_path.name,
            "participant": participant,
            "label": label
        })

df = pd.DataFrame(records)

print("\n========== DATASET REPORT ==========")

if not df.empty:
    print("\nTotal Images:", len(df))

    print("\nImages per Label:")
    print(df["label"].value_counts())

    print("\nImages per Participant:")
    print(df["participant"].value_counts())

    print("\nParticipant / Label Distribution:")
    print(pd.crosstab(df["participant"], df["label"]))

    df.to_csv("data/webcam/webcam_metadata.csv", index=False)

print("\nCorrupted Images:", len(corrupted))

if corrupted:
    print("\nCorrupted Files:")
    for path in corrupted:
        print(path)

print("\nMetadata saved successfully.")
print("====================================")
