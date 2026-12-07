
import os
import pandas as pd
import numpy as np

from how2sign_preprocess import process_clip

SELECTION_FILE = "how2sign_2000_selection.csv"
OUTPUT_DIR = "how2sign_dataset_2k"
SEQUENCE_DIR = os.path.join(OUTPUT_DIR, "sequences")


def main():
    os.makedirs(SEQUENCE_DIR, exist_ok=True)

    df = pd.read_csv(SELECTION_FILE)

    metadata = []
    successful = 0
    skipped = 0

    print("Starting How2Sign dataset preprocessing...")
    print("Selected clips:", len(df))

    for index, row in df.iterrows():
        clip_name = str(row["SENTENCE_NAME"])
        sentence = str(row["SENTENCE"]).strip()
        video_id = str(row["VIDEO_ID"])

        print(f"\nProcessing {index + 1}/{len(df)}: {clip_name}")

        try:
            sequence = process_clip(clip_name)

            if sequence is None or len(sequence) == 0:
                print("Skipped: no valid frames")
                skipped += 1
                continue

            if not np.isfinite(sequence).all():
                print("Skipped: invalid numerical values")
                skipped += 1
                continue

            filename = f"{index:05d}.npy"
            filepath = os.path.join(SEQUENCE_DIR, filename)

            np.save(filepath, sequence)

            metadata.append({
                "filename": filename,
                "clip_name": clip_name,
                "video_id": video_id,
                "sentence": sentence,
                "frames": len(sequence)
            })

            successful += 1
            print("Saved:", filename, "| Frames:", len(sequence))

        except Exception as error:
            print("Error:", error)
            skipped += 1

    metadata_df = pd.DataFrame(metadata)
    metadata_df.to_csv(
        os.path.join(OUTPUT_DIR, "metadata.csv"),
        index=False
    )

    print("\n========== DATASET BUILD COMPLETE ==========")
    print("Successful clips:", successful)
    print("Skipped clips:", skipped)
    print("Unique videos:", metadata_df["video_id"].nunique())
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
