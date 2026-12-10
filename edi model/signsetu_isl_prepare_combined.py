import argparse
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

ISLVT_DIR = Path("isl_dataset")
CSLRT_DIR = Path("ISL_CSLRT_Corpus")
EXTRA_VIDEO_CANDIDATES = [
    Path("ISL_Video_Dataset_61/Video_Dataset/Video_Dataset"),
    Path("archive/Video_Dataset/Video_Dataset"),
    Path("/Users/tejasjoshi/Downloads/archive/Video_Dataset/Video_Dataset"),
]
OUTPUT_DIR = Path("isl_combined_v4")

GLOSS_REPLACEMENTS = {
    "coffe": "coffee",
    "grandmother": "grand mother",
    "apet": "pet",
    "marraige": "marriage",
    "topings": "toppings",
    "seperate": "separate",
    "furnac": "furnace",
    "eyescolor": "eyes color",
    "congratulatiions": "congratulations",
    "donot": "do not",
    "dont": "do not",
    "fedup": "fed up",
}

EXTRA_VIDEO_MARATHI = {
    "bear": "अस्वल",
    "break": "ब्रेक / तोडणे",
    "brinjal": "वांगे",
    "budget": "अंदाजपत्रक",
    "busy": "व्यस्त",
    "cabbage": "कोबी",
    "carrot": "गाजर",
    "cauliflower": "फ्लॉवर",
    "chilli": "मिरची",
    "clean": "स्वच्छ",
    "close": "बंद",
    "come": "या",
    "cook": "स्वयंपाक करणे",
    "crocodile": "मगर",
    "cry": "रडणे",
    "cucumber": "काकडी",
    "deer": "हरीण",
    "drink": "पिणे",
    "elephant": "हत्ती",
    "exam": "परीक्षा",
    "fed up": "कंटाळलेला",
    "fever": "ताप",
    "giraffe": "जिराफ",
    "give": "द्या",
    "good afternoon": "शुभ दुपार",
    "good morning": "शुभ सकाळ",
    "hello": "नमस्कार",
    "hug": "मिठी",
    "injury": "दुखापत",
    "interview": "मुलाखत",
    "jump": "उडी मारणे",
    "karnataka": "कर्नाटक",
    "key": "किल्ली",
    "knife": "सुरी",
    "lemon": "लिंबू",
    "lion": "सिंह",
    "man": "माणूस",
    "maths": "गणित",
    "maybe": "कदाचित",
    "monkey": "माकड",
    "onion": "कांदा",
    "peacock": "मोर",
    "pigeon": "कबुतर",
    "pour": "ओतणे",
    "radish": "मुळा",
    "sparrow": "चिमणी",
    "still": "शांत / स्थिर",
    "switch": "बदलणे / स्विच",
    "tea": "चहा",
    "temple": "मंदिर",
    "thank you": "धन्यवाद",
    "tiger": "वाघ",
    "turtle": "कासव",
    "umbrella": "छत्री",
    "uncle": "काका",
    "vegetables": "भाज्या",
    "volcano": "ज्वालामुखी",
    "what is your name": "तुमचे नाव काय आहे?",
    "wife": "बायको",
    "writer": "लेखक",
    "wrong": "चुकीचे",
}

FOLDER_SENTENCE_ALIASES = {
    "which collegeschool are you from": "which college school are you from",
}

_WORKER_HOLISTIC = None


def normalize_gloss_text(gloss: str) -> str:
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", str(gloss).lower())
    out = []
    for tok in tokens:
        rep = GLOSS_REPLACEMENTS.get(tok, tok)
        out.extend(rep.split())
    return " ".join(out)


def _get_points(landmarks, count):
    if landmarks is None:
        return np.zeros((count, 3), dtype=np.float32), 0
    points = np.array([[p.x, p.y, p.z] for p in landmarks.landmark], dtype=np.float32)
    if points.shape != (count, 3):
        return np.zeros((count, 3), dtype=np.float32), 0
    return points, 1


def _init_worker():
    global _WORKER_HOLISTIC
    _WORKER_HOLISTIC = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def _extract_holistic_sequence(video_path: Path, holistic_model):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = holistic_model.process(rgb)

        pose, pose_ok = _get_points(result.pose_landmarks, 33)
        face, face_ok = _get_points(result.face_landmarks, 468)
        left, left_ok = _get_points(result.left_hand_landmarks, 21)
        right, right_ok = _get_points(result.right_hand_landmarks, 21)

        flags = np.array([pose_ok, face_ok, left_ok, right_ok], dtype=np.float32)
        frames.append(
            np.concatenate(
                [pose.flatten(), face.flatten(), left.flatten(), right.flatten(), flags]
            )
        )
    cap.release()
    if not frames:
        return None
    seq = np.stack(frames).astype(np.float32)
    if not np.isfinite(seq).all():
        return None
    return seq


def _process_one_video(item):
    idx, source, prefix, sentence_id, english_text, marathi_text, gloss_clean, vid_path_str, seq_dir_str = item
    dst_name = f"{prefix}_{idx:04d}.npy"
    dst = Path(seq_dir_str) / dst_name
    vid_path = Path(vid_path_str)

    if dst.exists():
        try:
            seq = np.load(dst)
        except Exception:
            dst.unlink(missing_ok=True)
            seq = None
    else:
        seq = None

    if seq is None:
        seq = _extract_holistic_sequence(vid_path, _WORKER_HOLISTIC)
        if seq is None or len(seq) < 8 or float(seq[:, 1629].mean()) < 0.1:
            return None
        tmp = Path(seq_dir_str) / f".tmp_{dst_name}"
        np.save(tmp, seq)
        os.replace(tmp, dst)

    return {
        "filename": dst_name,
        "source": source,
        "video": f"{vid_path.parent.name}/{vid_path.name}",
        "sentence_id": sentence_id,
        "english": english_text,
        "marathi": marathi_text,
        "gloss": gloss_clean,
        "frames": int(len(seq)),
        "features": int(seq.shape[1]),
        "left_hand_detection": round(float(seq[:, 1631].mean()), 4),
        "right_hand_detection": round(float(seq[:, 1632].mean()), 4),
    }


def _resolve_extra_video_dir(cli_dir: str | None) -> Path | None:
    if cli_dir:
        p = Path(cli_dir)
        return p if p.exists() else None
    for cand in EXTRA_VIDEO_CANDIDATES:
        if cand.exists():
            return cand
    return None


def main():
    parser = argparse.ArgumentParser(description="Build combined ISLVT + ISL_CSLRT_Corpus + 61-class ISL dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--extra-video-dir", type=str, default=None)
    parser.add_argument("--include-tilts", action="store_true", help="Include _left_tilt/_right_tilt copies.")
    args = parser.parse_args()

    seq_dir = OUTPUT_DIR / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = []

    # 1. Copy raw (T, 1633) ISLVT sequences from isl_dataset
    islvt_meta = pd.read_csv(ISLVT_DIR / "metadata.csv")
    print(f"Copying {len(islvt_meta)} ISLVT sequences...")
    for _, row in islvt_meta.iterrows():
        src = ISLVT_DIR / "sequences" / row["filename"]
        if not src.exists():
            continue
        dst_name = f"islvt_{row['filename']}"
        dst = seq_dir / dst_name
        if not dst.exists():
            shutil.copy2(src, dst)
        gloss_clean = normalize_gloss_text(row["gloss"])
        metadata_rows.append(
            {
                "filename": dst_name,
                "source": "islvt",
                "video": str(row["video"]),
                "sentence_id": f"islvt_{int(row['sentence_id'])}",
                "english": str(row["english"]).strip(),
                "marathi": str(row["marathi"]).strip(),
                "gloss": gloss_clean,
                "frames": int(row["frames"]),
                "features": int(row["features"]),
                "left_hand_detection": float(row["left_hand_detection"]),
                "right_hand_detection": float(row["right_hand_detection"]),
            }
        )

    # 2. Prepare extraction items from ISL_CSLRT_Corpus + optional 61-class ISL Video Dataset
    gloss_df = pd.read_csv(CSLRT_DIR / "corpus_csv_files/ISL Corpus sign glosses.csv")
    gloss_map = {
        str(r["Sentence"]).strip().lower(): normalize_gloss_text(str(r["SIGN GLOSSES"]))
        for _, r in gloss_df.iterrows()
    }

    folders = sorted([p for p in (CSLRT_DIR / "Videos_Sentence_Level").iterdir() if p.is_dir()])
    video_items = []
    idx = 0
    for folder_idx, folder in enumerate(folders):
        sent_key = folder.name.strip().lower()
        sent_key = FOLDER_SENTENCE_ALIASES.get(sent_key, sent_key)
        gloss_clean = gloss_map.get(sent_key, normalize_gloss_text(sent_key))
        english_text = sent_key
        videos = sorted([v for v in folder.iterdir() if v.is_file() and not v.name.startswith(".")])
        for vid in videos:
            video_items.append(
                (idx, "cslrt", "cslrt", f"cslrt_{folder_idx:03d}", english_text, "", gloss_clean, str(vid), str(seq_dir))
            )
            idx += 1

    extra_dir = _resolve_extra_video_dir(args.extra_video_dir)
    if extra_dir is not None:
        extra_folders = sorted([p for p in extra_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
        vid61_idx = 0
        for cls_idx, folder in enumerate(extra_folders):
            gloss_clean = normalize_gloss_text(folder.name)
            english_text = gloss_clean
            marathi_text = EXTRA_VIDEO_MARATHI.get(gloss_clean, "")
            videos = sorted(
                [
                    v
                    for v in folder.iterdir()
                    if v.is_file()
                    and not v.name.startswith(".")
                    and v.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")
                    and (args.include_tilts or ("_left_tilt" not in v.stem and "_right_tilt" not in v.stem))
                ]
            )
            for vid in videos:
                video_items.append(
                    (
                        vid61_idx,
                        "vid61",
                        "vid61",
                        f"vid61_{cls_idx:03d}",
                        english_text,
                        marathi_text,
                        gloss_clean,
                        str(vid),
                        str(seq_dir),
                    )
                )
                vid61_idx += 1
        print(f"Included {vid61_idx} clips from {extra_dir} ({len(extra_folders)} classes).", flush=True)
    else:
        print("No extra 61-class ISL video directory found; using ISLVT + CSLRT only.", flush=True)

    print(f"Extracting/loading {len(video_items)} video sequences ({args.workers} workers)...", flush=True)
    skipped = 0
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futures = [pool.submit(_process_one_video, item) for item in video_items]
        for fut in as_completed(futures):
            res = fut.result()
            completed += 1
            if res is None:
                skipped += 1
            else:
                metadata_rows.append(res)
            if completed % 50 == 0 or completed == len(video_items):
                print(f"  Processed {completed}/{len(video_items)} (skipped={skipped})", flush=True)

    meta_df = pd.DataFrame(metadata_rows).sort_values("filename").reset_index(drop=True)
    meta_df.to_csv(OUTPUT_DIR / "metadata.csv", index=False)

    # 3. Build leak-free recording-level splits
    rng = np.random.default_rng(args.seed)
    train_rows, val_rows, test_rows = [], [], []

    islvt_val_df = pd.read_csv("isl_dataset_v3/validation.csv")
    islvt_test_df = pd.read_csv("isl_dataset_v3/test.csv")
    islvt_val_files = {f"islvt_{fn}" for fn in islvt_val_df["filename"]}
    islvt_test_files = {f"islvt_{fn}" for fn in islvt_test_df["filename"]}

    for _, row in meta_df[meta_df["source"] == "islvt"].iterrows():
        rec = row.to_dict()
        if row["filename"] in islvt_val_files:
            val_rows.append(rec)
        elif row["filename"] in islvt_test_files:
            test_rows.append(rec)
        else:
            train_rows.append(rec)

    def _split_grouped_source(source_df, val_test_two_threshold=15):
        for _, group in source_df.groupby("sentence_id", sort=True):
            idxs = list(group.index)
            rng.shuffle(idxs)
            n = len(idxs)
            if n >= val_test_two_threshold:
                val_rows.extend(source_df.loc[idxs[0:2]].to_dict("records"))
                test_rows.extend(source_df.loc[idxs[2:4]].to_dict("records"))
                train_rows.extend(source_df.loc[idxs[4:]].to_dict("records"))
            elif n >= 5:
                val_rows.append(source_df.loc[idxs[0]].to_dict())
                test_rows.append(source_df.loc[idxs[1]].to_dict())
                train_rows.extend(source_df.loc[idxs[2:]].to_dict("records"))
            elif n >= 3:
                val_rows.append(source_df.loc[idxs[0]].to_dict())
                train_rows.extend(source_df.loc[idxs[1:]].to_dict("records"))
            else:
                train_rows.extend(source_df.loc[idxs].to_dict("records"))

    _split_grouped_source(meta_df[meta_df["source"] == "cslrt"], val_test_two_threshold=999999)
    vid61_df = meta_df[meta_df["source"] == "vid61"]
    if not vid61_df.empty:
        _split_grouped_source(vid61_df, val_test_two_threshold=15)

    def save_split(rows, filename):
        sdf = pd.DataFrame(rows).sort_values("filename").reset_index(drop=True)
        sdf.to_csv(OUTPUT_DIR / filename, index=False)
        return sdf

    train_df = save_split(train_rows, "train.csv")
    val_df = save_split(val_rows, "validation.csv")
    test_df = save_split(test_rows, "test.csv")

    vocab_tokens = sorted({tok for g in train_df["gloss"] for tok in str(g).split()})
    token_to_id = {"<PAD>": 0, "<UNK>": 1}
    for i, tok in enumerate(vocab_tokens, start=2):
        token_to_id[tok] = i
    id_to_token = {str(v): k for k, v in token_to_id.items()}

    with open(OUTPUT_DIR / "gloss_vocabulary.json", "w") as f:
        json.dump({"token_to_id": token_to_id, "id_to_token": id_to_token}, f, indent=2)

    assert not (set(train_df["filename"]) & set(val_df["filename"]))
    assert not (set(train_df["filename"]) & set(test_df["filename"]))
    assert not (set(val_df["filename"]) & set(test_df["filename"]))

    for sname, sdf in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        oov = [tok for g in sdf["gloss"] for tok in str(g).split() if tok not in token_to_id]
        print(f"{sname:10s}: {len(sdf)} clips | OOV tokens: {len(oov)}")
    print("Combined vocabulary size:", len(token_to_id))
    print("Unique gloss sentences:", meta_df["gloss"].nunique())


if __name__ == "__main__":
    main()
