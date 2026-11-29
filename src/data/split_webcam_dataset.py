
import pandas as pd
from pathlib import Path

# Project paths
metadata_path = Path("data/webcam/webcam_metadata.csv")
output_dir = Path("data/splits")
output_dir.mkdir(parents=True, exist_ok=True)

# Load metadata
df = pd.read_csv(metadata_path)

# Assign participants (NO participant overlap)
train_people = ["p01", "p02", "p04", "p05"]
val_people = ["p07"]
test_people = ["p06"]

# Split by participant
train_df = df[df["participant"].isin(train_people)].copy()
val_df = df[df["participant"].isin(val_people)].copy()
test_df = df[df["participant"].isin(test_people)].copy()

# Add image paths
for split_df in [train_df, val_df, test_df]:
    split_df["filepath"] = split_df.apply(
        lambda row: str(
            Path("data/webcam") / row["label"] / row["filename"]
        ).replace("\\", "/"),
        axis=1
    )

# Verify no participant leakage
train_ids = set(train_df["participant"])
val_ids = set(val_df["participant"])
test_ids = set(test_df["participant"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

# Save splits
train_df.to_csv(output_dir / "webcam_train.csv", index=False)
val_df.to_csv(output_dir / "webcam_val.csv", index=False)
test_df.to_csv(output_dir / "webcam_test.csv", index=False)

# Report
print("\n========== SPLIT REPORT ==========")

for name, split_df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(f"\n{name}: {len(split_df)} images")
    print("Participants:", sorted(split_df["participant"].unique()))
    print(split_df["label"].value_counts().to_string())

print("\nParticipant Leakage: NONE")
print("Total:", len(train_df) + len(val_df) + len(test_df))
print("=================================")
