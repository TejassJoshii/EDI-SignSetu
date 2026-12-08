import os
import shutil
import pandas as pd
import numpy as np

from how2sign_preprocess import process_clip

SELECTION = "how2sign_8000_selection.csv"
OLD_METADATA = "how2sign_dataset_2k/metadata.csv"
OLD_SEQUENCE_DIR = "how2sign_dataset_2k/sequences"

OUTPUT_DIR = "how2sign_dataset_8k"
SEQUENCE_DIR = os.path.join(OUTPUT_DIR, "sequences")
SPLIT_DIR = os.path.join(OUTPUT_DIR, "splits")

MIN_FRAMES = 10


def main():
    os.makedirs(SEQUENCE_DIR, exist_ok=True)
    os.makedirs(SPLIT_DIR, exist_ok=True)

    selected = pd.read_csv(SELECTION)
    old_metadata = pd.read_csv(OLD_METADATA)

    old_lookup = {
        row["clip_name"]: row
        for _, row in old_metadata.iterrows()
    }

    metadata = []
    successful = 0
    skipped = 0
    copied = 0
    processed = 0

    print("Building expanded How2Sign dataset")
    print("Selected clips:", len(selected))
    print("Output:", OUTPUT_DIR)

    for index, row in selected.iterrows():
        clip_name = str(row["SENTENCE_NAME"])
        video_id = str(row["VIDEO_ID"])
        sentence = str(row["SENTENCE"]).strip()
        split = str(row["SPLIT"])
        source = str(row["SOURCE"])

        filename = f"{index:05d}.npy"
        destination = os.path.join(SEQUENCE_DIR, filename)

        try:
            if source == "original":
                old_row = old_lookup.get(clip_name)

                if old_row is None:
                    print("SKIPPED: original metadata missing:", clip_name)
                    skipped += 1
                    continue

                old_path = os.path.join(
                    OLD_SEQUENCE_DIR,
                    str(old_row["filename"])
                )

                if not os.path.isfile(old_path):
                    print("SKIPPED: original sequence missing:", clip_name)
                    skipped += 1
                    continue

                sequence = np.load(old_path).astype(np.float32)
                copied += 1

            else:
                sequence = process_clip(clip_name)
                processed += 1

            if sequence is None or sequence.ndim != 2:
                print("SKIPPED: invalid sequence:", clip_name)
                skipped += 1
                continue

            if sequence.shape[1] != 411:
                print("SKIPPED: wrong feature count:", clip_name)
                skipped += 1
                continue

            if len(sequence) < MIN_FRAMES:
                print("SKIPPED: fewer than 10 frames:", clip_name)
                skipped += 1
                continue

            if not np.isfinite(sequence).all():
                print("SKIPPED: non-finite values:", clip_name)
                skipped += 1
                continue

            np.save(destination, sequence)

            metadata.append({
                "filename": filename,
                "clip_name": clip_name,
                "video_id": video_id,
                "sentence": sentence,
                "frames": len(sequence),
                "split": split,
                "source": source
            })

            successful += 1

        except Exception as error:
            print("ERROR:", clip_name, "|", repr(error))
            skipped += 1

        if (index + 1) % 100 == 0:
            print(
                f"Progress: {index + 1}/{len(selected)} "
                f"| successful: {successful} | skipped: {skipped}"
            )

    metadata_df = pd.DataFrame(metadata)

    metadata_df.to_csv(
        os.path.join(OUTPUT_DIR, "metadata.csv"),
        index=False
    )

    for split in ["train", "validation", "test"]:
        split_df = metadata_df[
            metadata_df["split"] == split
        ].copy()

        split_df.to_csv(
            os.path.join(SPLIT_DIR, f"{split}.csv"),
            index=False
        )

    print("\n========== BUILD COMPLETE ==========")
    print("Selected:", len(selected))
    print("Successful:", successful)
    print("Skipped:", skipped)
    print("Original sequences copied:", copied)
    print("New clips processed:", processed)
    print("Unique videos:", metadata_df["video_id"].nunique())
    print("Output folder:", OUTPUT_DIR)
    print("\nFinal split counts:")
    print(metadata_df.groupby("split").size())


if __name__ == "__main__":
    main()
