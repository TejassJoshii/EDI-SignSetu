import numpy as np
import pandas as pd
from pathlib import Path

SOURCE = Path("isl_dataset")
OUTPUT = Path("isl_dataset_v2")
SEQUENCES = OUTPUT / "sequences"

SEQUENCES.mkdir(parents=True, exist_ok=True)


def transform_sequence(sequence):
    x = sequence.copy().astype(np.float32)

    pose = x[:, :99].reshape(-1, 33, 3).copy()

    pose_ok = x[:, 1629] > 0.5
    left_ok = x[:, 1631] > 0.5
    right_ok = x[:, 1632] > 0.5

    left_shoulder = pose[:, 11]
    right_shoulder = pose[:, 12]

    center = (left_shoulder + right_shoulder) / 2.0

    shoulder_width = np.linalg.norm(
        left_shoulder[:, :2] - right_shoulder[:, :2],
        axis=1
    )

    valid_reference = pose_ok & (shoulder_width > 0.02)
    scale = np.maximum(shoulder_width, 0.08)

    # Normalize pose XYZ together.
    pose_relative = pose.copy()

    pose_relative[valid_reference] = (
        pose[valid_reference]
        - center[valid_reference, None, :]
    ) / scale[valid_reference, None, None]

    pose_relative[~pose_ok] = 0.0
    x[:, :99] = pose_relative.reshape(-1, 99)

    # Normalize hands using the same body reference.
    for start, end, detected in [
        (1503, 1566, left_ok),
        (1566, 1629, right_ok)
    ]:
        original_hand = x[:, start:end].reshape(-1, 21, 3).copy()
        hand = original_hand.copy()

        normalize_hand = detected & valid_reference

        hand[normalize_hand] = (
            original_hand[normalize_hand]
            - center[normalize_hand, None, :]
        ) / scale[normalize_hand, None, None]

        hand[~detected] = 0.0
        x[:, start:end] = hand.reshape(-1, 63)

    # Face and detection flags remain unchanged.
    return x


df = pd.read_csv(SOURCE / "metadata.csv")

print("BODY-RELATIVE NORMALIZATION V2")
print("Recordings:", len(df))

for index, row in df.iterrows():
    filename = row["filename"]

    original = np.load(SOURCE / "sequences" / filename)
    transformed = transform_sequence(original)

    np.save(SEQUENCES / filename, transformed)

    if (index + 1) % 25 == 0 or index + 1 == len(df):
        print(f"Processed {index + 1}/{len(df)}")

df.to_csv(OUTPUT / "metadata.csv", index=False)

print("\nNORMALIZATION COMPLETE")
print("Output folder:", OUTPUT)
print("Original dataset untouched.")
