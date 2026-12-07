
import os
import numpy as np
import pandas as pd

from how2sign_preprocess import process_clip

ANNOTATION_FILE = "how2sign_realigned_train.csv"
DATASET_DIR = "openpose_output/json"
OUTPUT_DIR = "how2sign_pilot"

MAX_CLIPS = 100


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading How2Sign annotations...")

    df = pd.read_csv(ANNOTATION_FILE, sep="\t")

    # Keep only clips with an existing OpenPose folder
    available_folders = set(os.listdir(DATASET_DIR))

    df = df[
        df["SENTENCE_NAME"].astype(str).isin(available_folders)
    ].copy()

    # Pilot sample
    df = df.head(MAX_CLIPS)

    sequences = []
    sentences = []
    video_ids = []
    clip_names = []

    print("Preparing pilot dataset...")

    for index, row in df.iterrows():
        clip_name = str(row["SENTENCE_NAME"])
        sentence = str(row["SENTENCE"]).strip()
        video_id = str(row["VIDEO_ID"])

        if not sentence:
            continue

        sequence = process_clip(clip_name)

        if sequence is None or len(sequence) == 0:
            print("Skipping invalid clip:", clip_name)
            continue

        sequences.append(sequence)
        sentences.append(sentence)
        video_ids.append(video_id)
        clip_names.append(clip_name)

        print(
            f"Processed {len(sequences)}: {clip_name} "
            f"| Frames: {len(sequence)}"
        )

    if not sequences:
        print("ERROR: No valid training examples found.")
        return

    # Save each variable-length sequence separately
    np.savez_compressed(
        os.path.join(OUTPUT_DIR, "sequences.npz"),
        *sequences
    )

    metadata = pd.DataFrame({
        "clip_name": clip_names,
        "video_id": video_ids,
        "sentence": sentences
    })

    metadata.to_csv(
        os.path.join(OUTPUT_DIR, "metadata.csv"),
        index=False
    )

    print("\nPILOT DATASET CREATED!")
    print("Valid examples:", len(sequences))
    print("Unique original videos:", metadata["video_id"].nunique())
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
