import numpy as np
import pandas as pd
import shutil
from pathlib import Path

SOURCE = Path("isl_dataset")
OUTPUT = Path("isl_dataset_v3")
TEMP = Path("isl_dataset_v3_building")

# Calculated exclusively from the 116 training recordings.
TRAINING_SCALE = 0.17409

FEATURES = 1633
POSE_START, POSE_END = 0, 99
LEFT_START, LEFT_END = 1503, 1566
RIGHT_START, RIGHT_END = 1566, 1629

def transform_sequence(sequence):
    x = sequence.copy().astype(np.float32)

    if x.ndim != 2 or x.shape[1] != FEATURES:
        raise ValueError(f"Unexpected sequence shape: {x.shape}")

    if not np.isfinite(x).all():
        raise ValueError("Non-finite values in source sequence.")

    pose = x[:, POSE_START:POSE_END].reshape(-1, 33, 3).copy()

    pose_ok = x[:, 1629] > 0.5
    left_ok = x[:, 1631] > 0.5
    right_ok = x[:, 1632] > 0.5

    if not np.any(pose_ok):
        raise ValueError("Recording has no detected pose frames.")

    # Calculate one robust centre for the entire recording.
    shoulder_midpoints = (
        pose[pose_ok, 11, :2] + pose[pose_ok, 12, :2]
    ) / 2.0

    centre = np.median(shoulder_midpoints, axis=0)

    # Transform pose X/Y; preserve original Z.
    pose[pose_ok, :, :2] = (
        pose[pose_ok, :, :2] - centre[None, None, :]
    ) / TRAINING_SCALE

    pose[~pose_ok] = 0.0
    x[:, POSE_START:POSE_END] = pose.reshape(-1, 99)

    # Transform hand X/Y using the same recording-level centre.
    for start, end, detected in [
        (LEFT_START, LEFT_END, left_ok),
        (RIGHT_START, RIGHT_END, right_ok)
    ]:
        hand = x[:, start:end].reshape(-1, 21, 3).copy()

        hand[detected, :, :2] = (
            hand[detected, :, :2] - centre[None, None, :]
        ) / TRAINING_SCALE

        hand[~detected] = 0.0
        x[:, start:end] = hand.reshape(-1, 63)

    # Face and detection flags are intentionally unchanged.
    return x


def main():
    if OUTPUT.exists() or TEMP.exists():
        raise FileExistsError(
            "V3 output or temporary folder already exists. "
            "Nothing was overwritten."
        )

    required = [
        "metadata.csv",
        "train.csv",
        "validation.csv",
        "test.csv",
        "gloss_vocabulary.json"
    ]

    for filename in required:
        if not (SOURCE / filename).is_file():
            raise FileNotFoundError(f"Missing source file: {filename}")

    metadata = pd.read_csv(SOURCE / "metadata.csv")

    print("SIGNSETU V3 PREPROCESSING")
    print("Source recordings:", len(metadata))
    print("Training-only scale:", TRAINING_SCALE)

    TEMP.mkdir(parents=True)

    try:
        (TEMP / "sequences").mkdir()

        for index, row in metadata.iterrows():
            filename = row["filename"]
            source_path = SOURCE / "sequences" / filename

            if not source_path.is_file():
                raise FileNotFoundError(source_path)

            original = np.load(source_path)
            transformed = transform_sequence(original)

            np.save(TEMP / "sequences" / filename, transformed)

            if (index + 1) % 25 == 0 or index + 1 == len(metadata):
                print(f"Processed {index + 1}/{len(metadata)}")

        # Copy metadata, splits and vocabulary without changing them.
        for filename in required:
            shutil.copy2(SOURCE / filename, TEMP / filename)

        # Verify every output sequence.
        for filename in metadata["filename"]:
            original = np.load(SOURCE / "sequences" / filename)
            result = np.load(TEMP / "sequences" / filename)

            if result.shape != original.shape:
                raise ValueError(f"Shape mismatch: {filename}")

            if not np.isfinite(result).all():
                raise ValueError(f"Non-finite output: {filename}")

            # Face and detection flags must remain exactly unchanged.
            if not np.array_equal(original[:, 99:1503],
                                  result[:, 99:1503]):
                raise ValueError(f"Face features changed: {filename}")

            if not np.array_equal(original[:, 1629:1633],
                                  result[:, 1629:1633]):
                raise ValueError(f"Detection flags changed: {filename}")

            # Z coordinates must remain unchanged.
            original_pose = original[:, :99].reshape(-1, 33, 3)
            result_pose = result[:, :99].reshape(-1, 33, 3)

            if not np.array_equal(original_pose[:, :, 2],
                                  result_pose[:, :, 2]):
                raise ValueError(f"Pose Z changed: {filename}")

        # Publish the completed dataset only after verification.
        TEMP.rename(OUTPUT)

    except Exception:
        print("Preprocessing failed. Temporary output retained for inspection.")
        raise

    print("\nV3 PREPROCESSING AND VALIDATION PASSED")
    print("Recordings:", len(metadata))
    print("Features per frame:", FEATURES)
    print("Output:", OUTPUT)
    print("Original V1 and V2 datasets untouched.")


if __name__ == "__main__":
    main()
