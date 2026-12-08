
import os
import json
import glob
import numpy as np

DATASET_DIR = "openpose_output/json"

LANDMARK_GROUPS = [
    "pose_keypoints_2d",
    "face_keypoints_2d",
    "hand_left_keypoints_2d",
    "hand_right_keypoints_2d"
]


def extract_frame(json_path):
    with open(json_path, "r") as file:
        data = json.load(file)

    people = data.get("people", [])

    if not people:
        return None

    person = people[0]
    frame_features = []

    for group in LANDMARK_GROUPS:
        values = person.get(group, [])

        if not values:
            return None

        points = np.array(values, dtype=np.float32).reshape(-1, 3)
        frame_features.extend(points.flatten())

    return np.array(frame_features, dtype=np.float32)


def normalize_frame(frame):
    """Normalize coordinates using shoulder midpoint and distance."""

    points = frame.reshape(137, 3).copy()

    left_shoulder = points[2]
    right_shoulder = points[5]

    # Require reliable shoulder detection
    if left_shoulder[2] <= 0.5 or right_shoulder[2] <= 0.5:
        return None

    center = (left_shoulder[:2] + right_shoulder[:2]) / 2

    scale = np.linalg.norm(left_shoulder[:2] - right_shoulder[:2])

    if scale < 1e-6:
        return None

    valid = points[:, 2] > 0

    points[valid, :2] = (points[valid, :2] - center) / scale
    points[~valid, :2] = 0

    return points.flatten()


def process_clip(clip_name):
    clip_path = os.path.join(DATASET_DIR, clip_name)
    json_files = sorted(glob.glob(os.path.join(clip_path, "*.json")))

    frames = []

    for json_file in json_files:
        features = extract_frame(json_file)

        if features is None:
            continue

        normalized = normalize_frame(features)

        if normalized is not None:
            frames.append(normalized)

    if not frames:
        return None

    return np.stack(frames)


if __name__ == "__main__":

    sample_clip = "--7E2sU6zP4_10-5-rgb_front"

    print("Testing normalized preprocessing...")

    sequence = process_clip(sample_clip)

    if sequence is not None:
        print("SUCCESS!")
        print("Clip:", sample_clip)
        print("Sequence shape:", sequence.shape)
        print("All values finite:", np.isfinite(sequence).all())
        print("Normalized X range:",
              round(float(sequence.reshape(-1, 137, 3)[:, :, 0].min()), 3),
              round(float(sequence.reshape(-1, 137, 3)[:, :, 0].max()), 3))
        print("Normalized Y range:",
              round(float(sequence.reshape(-1, 137, 3)[:, :, 1].min()), 3),
              round(float(sequence.reshape(-1, 137, 3)[:, :, 1].max()), 3))
    else:
        print("ERROR: No valid frames found.")
