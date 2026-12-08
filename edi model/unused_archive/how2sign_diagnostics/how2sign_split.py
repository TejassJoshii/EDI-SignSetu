
import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_DIR = "how2sign_dataset_2k"
METADATA_FILE = os.path.join(DATASET_DIR, "metadata.csv")
OUTPUT_DIR = os.path.join(DATASET_DIR, "splits")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(METADATA_FILE)

    # Split original video IDs, not individual sentence clips
    video_ids = df["video_id"].unique()

    train_videos, temp_videos = train_test_split(
        video_ids,
        test_size=0.20,
        random_state=42
    )

    val_videos, test_videos = train_test_split(
        temp_videos,
        test_size=0.50,
        random_state=42
    )

    # Assign every clip according to its original video
    train_df = df[df["video_id"].isin(train_videos)].copy()
    val_df = df[df["video_id"].isin(val_videos)].copy()
    test_df = df[df["video_id"].isin(test_videos)].copy()

    # Save split metadata
    train_df.to_csv(
        os.path.join(OUTPUT_DIR, "train.csv"),
        index=False
    )

    val_df.to_csv(
        os.path.join(OUTPUT_DIR, "validation.csv"),
        index=False
    )

    test_df.to_csv(
        os.path.join(OUTPUT_DIR, "test.csv"),
        index=False
    )

    # Verify that no original video appears in multiple splits
    train_set = set(train_videos)
    val_set = set(val_videos)
    test_set = set(test_videos)

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    print("\n========== DATASET SPLIT COMPLETE ==========")
    print("Training videos:", len(train_set))
    print("Validation videos:", len(val_set))
    print("Testing videos:", len(test_set))

    print("\nTraining clips:", len(train_df))
    print("Validation clips:", len(val_df))
    print("Testing clips:", len(test_df))

    print("\nVideo leakage check: PASSED")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
