import csv
import os
import threading

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from signsetu_isl_model import (
    FEATURE_DIM,
    build_isl_multitask_model,
    extract_view_invariant_features,
    get_output_length,
)
from signsetu_isl_prepare_v3_splits import normalize_gloss_text
from signsetu_isl_train_v3_cpu import (
    BASE,
    BEST_CHECKPOINT_PATH,
    PILOT_CHECKPOINT_PATH,
    SENTENCES_PATH,
    STATS_PATH,
    build_sentence_catalog,
    decode_logits,
    hybrid_score_sequence,
    is_v3_scaled_dataset,
    load_normalization_stats,
    load_sentence_catalog,
    load_vocabulary,
    normalize_sequence,
    prepare_lexicon_tensors,
)


_ISL_INFER_LOCK = threading.Lock()


def _get_points(landmarks, count):
    if landmarks is None:
        return np.zeros((count, 3), dtype=np.float32), 0
    points = np.array([[p.x, p.y, p.z] for p in landmarks.landmark], dtype=np.float32)
    if points.shape != (count, 3):
        return np.zeros((count, 3), dtype=np.float32), 0
    return points, 1


def extract_holistic_frame(rgb_frame: np.ndarray, holistic_model):
    """Extract a single (1633,) MediaPipe Holistic feature vector and return (feat, result)."""
    result = holistic_model.process(rgb_frame)
    pose, pose_ok = _get_points(result.pose_landmarks, 33)
    face, face_ok = _get_points(result.face_landmarks, 468)
    left, left_ok = _get_points(result.left_hand_landmarks, 21)
    right, right_ok = _get_points(result.right_hand_landmarks, 21)

    flags = np.array([pose_ok, face_ok, left_ok, right_ok], dtype=np.float32)
    feat = np.concatenate(
        [pose.flatten(), face.flatten(), left.flatten(), right.flatten(), flags]
    ).astype(np.float32)
    return feat, result


def extract_landmarks_from_video(video_path: str) -> np.ndarray:
    """Extract (T, 1633) MediaPipe Holistic features matching signsetu_isl_preprocess.py."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")

    frames = []
    holistic = mp.solutions.holistic
    with holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            feat, _ = extract_holistic_frame(rgb, model)
            frames.append(feat)

    cap.release()
    if not frames:
        raise ValueError("No readable frames found in video.")
    return np.stack(frames).astype(np.float32)


def load_sentence_lookup(base_dir=BASE):
    """Map normalized gloss strings -> (english, marathi) from metadata.csv."""
    lookup = {}
    entries = []
    with open(os.path.join(base_dir, "metadata.csv"), "r", newline="") as f:
        for row in csv.DictReader(f):
            gloss_norm = normalize_gloss_text(row["gloss"])
            marathi = str(row.get("marathi", "")).strip()
            if marathi.lower() == "nan":
                marathi = ""
            info = {
                "gloss": gloss_norm,
                "english": str(row["english"]).strip(),
                "marathi": marathi,
                "tokens": set(gloss_norm.split()),
            }
            existing = lookup.get(gloss_norm)
            if existing is None or (not existing["marathi"] and info["marathi"]):
                lookup[gloss_norm] = info
            entries.append(info)
    return lookup, entries


def load_isl_v3_bundle(
    checkpoint_path=BEST_CHECKPOINT_PATH,
    stats_path=STATS_PATH,
    sentences_path=SENTENCES_PATH,
    base_dir=BASE,
):
    word_to_id, id_to_token, num_classes = load_vocabulary(base_dir)
    if os.path.exists(sentences_path):
        sentence_list, sentence_to_id = load_sentence_catalog(sentences_path)
    else:
        sentence_list, sentence_to_id = build_sentence_catalog(base_dir)

    ckpt = checkpoint_path if os.path.exists(checkpoint_path) else PILOT_CHECKPOINT_PATH
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"No ISL v3 checkpoint found at {checkpoint_path}. "
            "Run: python signsetu_isl_train_v3_cpu.py"
        )
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"Missing normalization stats at {stats_path}. "
            "Run: python signsetu_isl_train_v3_cpu.py"
        )

    with tf.device("/CPU:0"):
        model = build_isl_multitask_model(
            num_classes=num_classes,
            num_sentences=len(sentence_list),
            input_dim=FEATURE_DIM,
        )
        model.load_weights(ckpt)

    stats = load_normalization_stats(stats_path)
    lookup, entries = load_sentence_lookup(base_dir)
    cand_yb, cand_ll, _ = prepare_lexicon_tensors(sentence_list, word_to_id)
    return {
        "model": model,
        "stats": stats,
        "word_to_id": word_to_id,
        "id_to_token": id_to_token,
        "sentence_list": sentence_list,
        "sentence_to_id": sentence_to_id,
        "cand_yb": cand_yb,
        "cand_ll": cand_ll,
        "lookup": lookup,
        "entries": entries,
        "checkpoint": ckpt,
        "base_dir": base_dir,
        "v3_scaled": is_v3_scaled_dataset(base_dir),
    }


def _predict_from_raw_1633(bundle, sequence_1633: np.ndarray, already_v3_scaled: bool):
    feats = extract_view_invariant_features(
        sequence_1633,
        already_v3_scaled=already_v3_scaled,
    )
    norm_seq = normalize_sequence(feats, bundle["stats"])
    x = tf.convert_to_tensor(norm_seq[np.newaxis, :, :], dtype=tf.float32)
    input_length = tf.constant([get_output_length(len(norm_seq))], dtype=tf.int32)

    with _ISL_INFER_LOCK:
        with tf.device("/CPU:0"):
            outputs = bundle["model"](x, training=False)
        ctc_logits = outputs["ctc_logits"]
        sent_logits = outputs["sentence_logits"]

        pred_ids = decode_logits(ctc_logits, input_length, beam_width=10)[0]
        ctc_tokens = [
            bundle["id_to_token"][str(int(t))]
            for t in pred_ids
            if str(int(t)) in bundle["id_to_token"] and int(t) > 0
        ]
        raw_ctc_gloss = " ".join(ctc_tokens)

        best_sid, hybrid_conf, sent_prob = hybrid_score_sequence(
            ctc_logits,
            sent_logits,
            input_length[0],
            bundle["cand_yb"],
            bundle["cand_ll"],
        )
    hybrid_gloss = bundle["sentence_list"][best_sid]

    # Prefer exact CTC match if it hits a known gloss; otherwise use hybrid lexicon rescoring.
    if raw_ctc_gloss in bundle["lookup"]:
        gloss = raw_ctc_gloss
        match_info = bundle["lookup"][raw_ctc_gloss]
        match_type = "exact"
        overlap = 1.0
    elif hybrid_conf >= 0.08 or not ctc_tokens:
        gloss = hybrid_gloss
        match_info = bundle["lookup"].get(hybrid_gloss)
        match_type = "hybrid" if match_info else "none"
        overlap = hybrid_conf
    else:
        gloss = raw_ctc_gloss
        match_info = None
        match_type = "none"
        overlap = 0.0

    return {
        "gloss": gloss,
        "raw_ctc_gloss": raw_ctc_gloss,
        "tokens": gloss.split(),
        "english": match_info["english"] if match_info else gloss,
        "marathi": match_info["marathi"] if match_info else "",
        "match_type": match_type,
        "match_overlap": float(overlap),
        "confidence": float(hybrid_conf),
        "sentence_prob": float(sent_prob),
        "frames": int(len(sequence_1633)),
        "pose_rate": float(sequence_1633[:, 1629].mean()),
        "left_hand_rate": float(sequence_1633[:, 1631].mean()),
        "right_hand_rate": float(sequence_1633[:, 1632].mean()),
    }


def predict_from_v3_sequence(bundle, sequence: np.ndarray):
    """Predict gloss tokens from a dataset (T, 1633) sequence."""
    return _predict_from_raw_1633(bundle, sequence, already_v3_scaled=bundle.get("v3_scaled", False))


def predict_from_raw_sequence(bundle, raw_sequence: np.ndarray):
    """Predict gloss tokens from raw (unscaled) MediaPipe (T, 1633) frames."""
    return _predict_from_raw_1633(bundle, raw_sequence, already_v3_scaled=False)


def predict_from_video(bundle, video_path: str):
    raw_seq = extract_landmarks_from_video(video_path)
    return _predict_from_raw_1633(bundle, raw_seq, already_v3_scaled=False)
