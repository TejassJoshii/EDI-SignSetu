import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
TARGET_TOTAL = 8000
MAX_CLIPS_PER_VIDEO = 10

ANNOTATIONS = "how2sign_realigned_train.csv"
OLD_SPLITS = "how2sign_dataset_2k/splits"
OUTPUT = "how2sign_8000_selection.csv"
OPENPOSE_DIR = "openpose_output/json"


def main():
    print("Loading annotations...")
    annotations = pd.read_csv(ANNOTATIONS, sep="\t")
    annotations["VIDEO_ID"] = annotations["VIDEO_ID"].astype(str)
    annotations["SENTENCE_NAME"] = annotations["SENTENCE_NAME"].astype(str)

    print("Loading existing splits...")
    old = {}
    for split in ["train", "validation", "test"]:
        old[split] = pd.read_csv(
            os.path.join(OLD_SPLITS, f"{split}.csv")
        )

    old_video_sets = {
        split: set(df["video_id"].astype(str))
        for split, df in old.items()
    }

    all_old_videos = set.union(*old_video_sets.values())

    # Preserve original examples exactly.
    old_metadata = pd.read_csv("how2sign_dataset_2k/metadata.csv")
    selected_old = old_metadata[
        ["clip_name", "video_id", "sentence"]
    ].rename(columns={
        "clip_name": "SENTENCE_NAME",
        "video_id": "VIDEO_ID",
        "sentence": "SENTENCE"
    })
    selected_old["SOURCE"] = "original"

    print("Finding clips with matching OpenPose folders...")
    available = set(os.listdir(OPENPOSE_DIR))
    annotations = annotations[
        annotations["SENTENCE_NAME"].isin(available)
    ].copy()

    # Only new videos are sampled.
    remaining = annotations[
        ~annotations["VIDEO_ID"].isin(all_old_videos)
    ].copy()

    print("Existing clips:", len(selected_old))
    print("New matched clips:", len(remaining))
    print("New videos:", remaining["VIDEO_ID"].nunique())

    # Allocate new videos in the existing 80:10:10 proportions.
    videos = np.array(sorted(remaining["VIDEO_ID"].unique()))
    train_v, temp_v = train_test_split(
        videos, test_size=0.20, random_state=SEED
    )
    val_v, test_v = train_test_split(
        temp_v, test_size=0.50, random_state=SEED
    )

    new_video_sets = {
        "train": set(train_v),
        "validation": set(val_v),
        "test": set(test_v)
    }

    # Select clips proportionally to the remaining target.
    needed = TARGET_TOTAL - len(selected_old)
    per_split = {
        "train": round(needed * 0.80),
        "validation": round(needed * 0.10),
    }
    per_split["test"] = needed - sum(per_split.values())

    selected_new = []

    for split in ["train", "validation", "test"]:
        part = remaining[
            remaining["VIDEO_ID"].isin(new_video_sets[split])
        ].copy()

        # Randomize within each video, then cap clips per video.
        part = part.sample(frac=1, random_state=SEED)
        part = part.groupby("VIDEO_ID", group_keys=False).head(
            MAX_CLIPS_PER_VIDEO
        )

        count = min(per_split[split], len(part))
        part = part.sample(n=count, random_state=SEED)

        part["SOURCE"] = split
        selected_new.append(part)

        print(
            split,
            "| available after cap:", len(part),
            "| videos:", part["VIDEO_ID"].nunique()
        )

    new_df = pd.concat(selected_new, ignore_index=True)

    # Store split assignment explicitly for every selected clip.
    new_split_lookup = {}
    for split, videos_in_split in new_video_sets.items():
        for video in videos_in_split:
            new_split_lookup[video] = split

    selected_old["SPLIT"] = selected_old["VIDEO_ID"].map(
        lambda v: next(
            split for split, video_set in old_video_sets.items()
            if v in video_set
        )
    )
    new_df["SPLIT"] = new_df["VIDEO_ID"].map(new_split_lookup)

    combined = pd.concat(
        [selected_old, new_df],
        ignore_index=True
    )

    combined = combined.drop_duplicates(
        subset="SENTENCE_NAME"
    ).reset_index(drop=True)

    combined.to_csv(OUTPUT, index=False)

    print("\n========== SELECTION COMPLETE ==========")
    print("Total selected:", len(combined))
    print("Original clips preserved:", len(selected_old))
    print("New clips selected:", len(new_df))
    print("Unique videos:", combined["VIDEO_ID"].nunique())
    print("Duplicate clips:", combined["SENTENCE_NAME"].duplicated().sum())
    print("Output:", OUTPUT)
    print("\nSplit counts:")
    print(combined.groupby("SPLIT").size())


if __name__ == "__main__":
    main()
