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
    mirror_raw_sequence,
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


def resample_raw_sequence(
    raw_sequence: np.ndarray,
    timestamps=None,
    target_fps: float = 30.0,
    min_frames: int = 45,
    max_frames: int = 210,
) -> np.ndarray:
    """
    Resample a live-captured (T, 1633) sequence to ~target_fps using wall-clock
    timestamps so Conv1D strides and velocity deltas match 30 FPS training videos.
    """
    seq = np.asarray(raw_sequence, dtype=np.float32)
    T = len(seq)
    if T < 2:
        return seq

    if timestamps is not None and len(timestamps) == T:
        t = np.asarray(timestamps, dtype=np.float64) - float(timestamps[0])
        # Ensure strictly increasing timestamps for np.interp.
        for i in range(1, T):
            if t[i] <= t[i - 1]:
                t[i] = t[i - 1] + (1.0 / target_fps)
        duration = float(t[-1])
    else:
        duration = (T - 1) / target_fps
        t = np.linspace(0.0, duration, T, dtype=np.float64)

    if duration <= 0.1:
        return seq

    target_len = int(round(duration * target_fps)) + 1
    target_len = max(min_frames, min(max_frames, target_len))
    if target_len == T and timestamps is None:
        return seq

    t_grid = np.linspace(0.0, duration, target_len, dtype=np.float64)
    out = np.zeros((target_len, seq.shape[1]), dtype=np.float32)
    nn_idx = np.clip(np.searchsorted(t, t_grid, side="left"), 0, T - 1)
    out[:, -4:] = seq[nn_idx, -4:]

    # Interpolate each landmark stream strictly across its own valid (detected) frames
    # so zero-padded undetected frames never corrupt hand/pose positions.
    blocks = [
        (0, 99, 1629),       # pose
        (99, 1503, 1630),    # face
        (1503, 1566, 1631),  # left hand
        (1566, 1629, 1632),  # right hand
    ]
    for s_col, e_col, flag_col in blocks:
        valid_mask = seq[:, flag_col] > 0.5
        if not np.any(valid_mask):
            continue
        t_v = t[valid_mask]
        seq_v = seq[valid_mask, s_col:e_col]
        out_valid = out[:, flag_col] > 0.5
        # Bridge brief interior motion-blur dropouts (<= 5 resampled frames) smoothly.
        valid_indices = np.where(out_valid)[0]
        if len(valid_indices) >= 2:
            for k in range(len(valid_indices) - 1):
                gap = int(valid_indices[k + 1] - valid_indices[k] - 1)
                if 0 < gap <= 5:
                    out_valid[valid_indices[k] + 1:valid_indices[k + 1]] = True
                    out[valid_indices[k] + 1:valid_indices[k + 1], flag_col] = 1.0
        for d in range(e_col - s_col):
            interp_vals = np.interp(t_grid, t_v, seq_v[:, d]).astype(np.float32)
            out[out_valid, s_col + d] = interp_vals[out_valid]
    return out


def extract_landmarks_from_video(video_path: str, normalize_fps: bool = True) -> np.ndarray:
    """Extract (T, 1633) MediaPipe Holistic features normalized near 30 FPS."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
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
    seq = np.stack(frames).astype(np.float32)
    if normalize_fps and src_fps > 1.0 and (src_fps < 22.0 or src_fps > 38.0):
        timestamps = np.arange(len(seq), dtype=np.float64) / src_fps
        seq = resample_raw_sequence(seq, timestamps=timestamps, target_fps=30.0)
    return seq


def load_sentence_lookup(base_dir=BASE):
    """Map normalized gloss strings -> (english, marathi, sources) from metadata.csv."""
    lookup = {}
    entries = []
    with open(os.path.join(base_dir, "metadata.csv"), "r", newline="") as f:
        for row in csv.DictReader(f):
            gloss_norm = normalize_gloss_text(row["gloss"])
            marathi = str(row.get("marathi", "")).strip()
            if marathi.lower() == "nan":
                marathi = ""
            src = str(row.get("source", "islvt")).strip()
            info = {
                "gloss": gloss_norm,
                "english": str(row["english"]).strip(),
                "marathi": marathi,
                "source": src,
                "tokens": set(gloss_norm.split()),
            }
            existing = lookup.get(gloss_norm)
            if existing is None:
                info["sources"] = {src}
                lookup[gloss_norm] = info
            else:
                existing["sources"].add(src)
                if not existing["marathi"] and info["marathi"]:
                    existing["marathi"] = info["marathi"]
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


def _predict_from_raw_1633(
    bundle,
    sequence_1633: np.ndarray,
    already_v3_scaled: bool,
    allowed_sources=None,
):
    feats = extract_view_invariant_features(
        sequence_1633,
        already_v3_scaled=already_v3_scaled,
    )
    norm_seq = normalize_sequence(feats, bundle["stats"])
    x = tf.convert_to_tensor(norm_seq[np.newaxis, :, :], dtype=tf.float32)
    input_length = tf.constant([get_output_length(len(norm_seq))], dtype=tf.int32)

    sentence_list = bundle["sentence_list"]
    if allowed_sources:
        allowed_set = set(allowed_sources)
        keep_idx = [
            i for i, g in enumerate(sentence_list)
            if bundle["lookup"].get(g, {}).get("sources", set()) & allowed_set
        ]
        if not keep_idx:
            keep_idx = list(range(len(sentence_list)))
    else:
        keep_idx = list(range(len(sentence_list)))

    cand_yb = tf.gather(bundle["cand_yb"], keep_idx)
    cand_ll = tf.gather(bundle["cand_ll"], keep_idx)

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

        num_cands = int(cand_yb.shape[0])
        with tf.device("/CPU:0"):
            tiled = tf.tile(ctc_logits, [num_cands, 1, 1])
            il = tf.fill([num_cands], int(input_length[0]))
            ctc_losses = tf.nn.ctc_loss(
                labels=cand_yb,
                logits=tiled,
                label_length=cand_ll,
                logit_length=il,
                logits_time_major=False,
                blank_index=0,
            ).numpy()

    norm_ctc = ctc_losses / (cand_ll.numpy().astype(np.float32) + 2.0)
    full_sent_log_probs = tf.nn.log_softmax(sent_logits[0]).numpy()
    sub_sent_logits = sent_logits[0].numpy()[keep_idx]
    sub_sent_logits = sub_sent_logits - np.max(sub_sent_logits)
    sub_sent_probs = np.exp(sub_sent_logits)
    sub_sent_probs /= np.sum(sub_sent_probs)
    sent_nll = -np.log(np.maximum(sub_sent_probs, 1e-9))

    combined = 0.45 * norm_ctc + 0.55 * sent_nll
    neg = -combined
    neg -= np.max(neg)
    probs = np.exp(neg)
    probs /= np.sum(probs)

    ranked_local = np.argsort(combined)
    best_local = int(ranked_local[0])
    best_sid = keep_idx[best_local]
    hybrid_conf = float(probs[best_local])
    sent_prob = float(np.exp(full_sent_log_probs[best_sid]))
    hybrid_gloss = sentence_list[best_sid]

    top_candidates = []
    for loc_i in ranked_local[:3]:
        sid = keep_idx[int(loc_i)]
        g = sentence_list[sid]
        inf = bundle["lookup"].get(g)
        top_candidates.append(
            {
                "gloss": g,
                "english": inf["english"] if inf else g,
                "marathi": inf["marathi"] if inf else "",
                "confidence": float(probs[int(loc_i)]),
            }
        )

    raw_ctc_allowed = raw_ctc_gloss in bundle["lookup"] and (
        not allowed_sources
        or bool(bundle["lookup"][raw_ctc_gloss].get("sources", set()) & set(allowed_sources))
    )

    if raw_ctc_allowed:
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

    ctc_set = set(ctc_tokens)
    hyb_set = set(hybrid_gloss.split())
    ctc_overlap = (len(ctc_set & hyb_set) / max(len(ctc_set), 1)) if ctc_set else 0.0

    # Flag uncertain non-exact predictions: either low hybrid posterior (<0.25)
    # or zero word overlap with a non-empty CTC beam under moderate confidence (<0.45).
    ctc_disagrees = bool(ctc_set) and (ctc_overlap == 0.0) and (hybrid_conf < 0.45)
    low_confidence = (match_type != "exact") and (hybrid_conf < 0.25 or ctc_disagrees)

    return {
        "gloss": gloss,
        "raw_ctc_gloss": raw_ctc_gloss,
        "tokens": gloss.split(),
        "english": match_info["english"] if match_info else gloss,
        "marathi": match_info["marathi"] if match_info else "",
        "match_type": match_type,
        "match_overlap": float(overlap),
        "ctc_overlap": float(ctc_overlap),
        "confidence": float(hybrid_conf),
        "low_confidence": bool(low_confidence),
        "top_candidates": top_candidates,
        "sentence_prob": float(sent_prob),
        "frames": int(len(sequence_1633)),
        "pose_rate": float(sequence_1633[:, 1629].mean()),
        "left_hand_rate": float(sequence_1633[:, 1631].mean()),
        "right_hand_rate": float(sequence_1633[:, 1632].mean()),
    }


def predict_from_v3_sequence(bundle, sequence: np.ndarray, allowed_sources=None):
    """Predict gloss tokens from a dataset (T, 1633) sequence."""
    return _predict_from_raw_1633(
        bundle,
        sequence,
        already_v3_scaled=bundle.get("v3_scaled", False),
        allowed_sources=allowed_sources,
    )


def predict_from_raw_sequence(bundle, raw_sequence: np.ndarray, allowed_sources=None):
    """Predict gloss tokens from raw (unscaled) MediaPipe (T, 1633) frames."""
    return _predict_from_raw_1633(
        bundle,
        raw_sequence,
        already_v3_scaled=False,
        allowed_sources=allowed_sources,
    )


def predict_from_video(bundle, video_path: str, allowed_sources=None):
    raw_seq = extract_landmarks_from_video(video_path)
    return _predict_from_raw_1633(
        bundle,
        raw_seq,
        already_v3_scaled=False,
        allowed_sources=allowed_sources,
    )
