import argparse
from pathlib import Path
import re
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

BASE = Path("Indian Sign Language Video and Text dataset for sentences (ISLVT)")

def get_points(landmarks, count):
    if landmarks is None:
        return np.zeros((count, 3), dtype=np.float32), 0

    points = np.array(
        [[p.x, p.y, p.z] for p in landmarks.landmark],
        dtype=np.float32
    )

    if points.shape != (count, 3):
        return np.zeros((count, 3), dtype=np.float32), 0

    return points, 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default="isl_dataset")
    args = parser.parse_args()

    excel = BASE / "marathi-English_ISLgloss1.xlsx"
    output = Path(args.output)
    sequence_dir = output / "sequences"
    sequence_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(excel, skiprows=3)
    df.columns = df.columns.astype(str).str.strip()
    df = df.dropna(subset=["sr.no"])
    annotations = {
        int(row["sr.no"]): row
        for _, row in df.iterrows()
    }

    videos = sorted(BASE.glob("*.mp4"))
    if args.limit:
        videos = videos[:args.limit]

    holistic = mp.solutions.holistic
    metadata = []

    print("ISL LANDMARK EXTRACTION")
    print("Videos to process:", len(videos))
    print("Output:", output)

    with holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as model:

        for index, video in enumerate(videos):
            match = re.match(r"^\s*(\d+)", video.stem)
            if not match:
                print("SKIPPED: cannot identify sentence:", video.name)
                continue

            sentence_id = int(match.group(1))
            if sentence_id not in annotations:
                print("SKIPPED: annotation missing:", video.name)
                continue

            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                print("SKIPPED: unreadable video:", video.name)
                continue

            frames = []

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = model.process(rgb)

                pose, pose_ok = get_points(
                    result.pose_landmarks, 33
                )
                face, face_ok = get_points(
                    result.face_landmarks, 468
                )
                left, left_ok = get_points(
                    result.left_hand_landmarks, 21
                )
                right, right_ok = get_points(
                    result.right_hand_landmarks, 21
                )

                detection_flags = np.array(
                    [pose_ok, face_ok, left_ok, right_ok],
                    dtype=np.float32
                )

                feature = np.concatenate([
                    pose.flatten(),
                    face.flatten(),
                    left.flatten(),
                    right.flatten(),
                    detection_flags
                ])

                frames.append(feature)

            cap.release()

            if not frames:
                print("SKIPPED: no readable frames:", video.name)
                continue

            sequence = np.stack(frames).astype(np.float32)

            filename = f"{index:04d}.npy"
            np.save(sequence_dir / filename, sequence)

            row = annotations[sentence_id]

            metadata.append({
                "filename": filename,
                "video": video.name,
                "sentence_id": sentence_id,
                "english": str(row["English sentence"]).strip(),
                "marathi": str(row["Marathi sentence"]).strip(),
                "gloss": str(row["Indian sign language gloss"]).strip(),
                "frames": len(sequence),
                "features": sequence.shape[1],
                "left_hand_detection": round(float(sequence[:, -2].mean()), 4),
                "right_hand_detection": round(float(sequence[:, -1].mean()), 4)
            })

            print(
                f"{index + 1}/{len(videos)} | {video.name} | "
                f"shape={sequence.shape}"
            )

    pd.DataFrame(metadata).to_csv(
        output / "metadata.csv", index=False
    )

    print("\nEXTRACTION SUMMARY")
    print("Successful videos:", len(metadata))
    print("Failed/skipped videos:", len(videos) - len(metadata))
    print("Saved metadata:", output / "metadata.csv")

    if metadata:
        print("Feature dimensions:", metadata[0]["features"])
        print("All values finite:", all(
            np.isfinite(np.load(sequence_dir / row["filename"])).all()
            for row in metadata
        ))

if __name__ == "__main__":
    main()
