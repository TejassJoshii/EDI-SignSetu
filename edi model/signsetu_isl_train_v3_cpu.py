import argparse
import csv
import json
import os
import re

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import tensorflow as tf

from signsetu_isl_model import (
    FEATURE_DIM,
    build_isl_model,
    build_isl_multitask_model,
    extract_view_invariant_features,
    get_output_length,
    mirror_raw_sequence,
)
from signsetu_isl_prepare_v3_splits import normalize_gloss_text

DEFAULT_COMBINED_BASE = "isl_combined_v4"
BASE = DEFAULT_COMBINED_BASE if os.path.exists(DEFAULT_COMBINED_BASE) else "isl_dataset_v3"
CHECKPOINT_DIR = "signsetu_isl_checkpoints_v3"
BEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "isl_ctc_v3_cpu_best.weights.h5")
PILOT_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "isl_ctc_v3_cpu_pilot.weights.h5")
STATS_PATH = os.path.join(CHECKPOINT_DIR, "isl_v3_norm_stats.npz")
SENTENCES_PATH = os.path.join(CHECKPOINT_DIR, "isl_v3_sentences.json")

BATCH_SIZE = 16
EPOCHS = 70
LEARNING_RATE = 0.0025
PATIENCE = 22
SEED = 42


def is_v3_scaled_dataset(base_dir=BASE) -> bool:
    return os.path.basename(os.path.abspath(base_dir)) == "isl_dataset_v3"


def load_vocabulary(base_dir=BASE):
    with open(os.path.join(base_dir, "gloss_vocabulary.json"), "r") as f:
        vocab_data = json.load(f)

    if "token_to_id" in vocab_data:
        word_to_id = vocab_data["token_to_id"]
    elif "word_to_id" in vocab_data:
        word_to_id = vocab_data["word_to_id"]
    elif "vocab" in vocab_data:
        word_to_id = vocab_data["vocab"]
    else:
        word_to_id = vocab_data

    if isinstance(word_to_id, list):
        word_to_id = {word: i for i, word in enumerate(word_to_id)}

    id_to_token = vocab_data.get(
        "id_to_token",
        {str(v): k for k, v in word_to_id.items()},
    )
    num_classes = max(int(v) for v in word_to_id.values()) + 1
    return word_to_id, id_to_token, num_classes


def encode_gloss(gloss, word_to_id):
    normalized = normalize_gloss_text(gloss)
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized)
    unk_id = int(word_to_id["<UNK>"])
    return [int(word_to_id.get(w, unk_id)) for w in words]


def build_sentence_catalog(base_dir=BASE):
    """Build deterministic sorted sentence gloss list -> (sentence_list, sentence_to_id)."""
    glosses = set()
    for split in ["train.csv", "validation.csv", "test.csv", "metadata.csv"]:
        path = os.path.join(base_dir, split)
        if not os.path.exists(path):
            continue
        with open(path, "r", newline="") as f:
            for row in csv.DictReader(f):
                g = normalize_gloss_text(row["gloss"])
                if g:
                    glosses.add(g)
    sentence_list = sorted(glosses)
    sentence_to_id = {g: i for i, g in enumerate(sentence_list)}
    return sentence_list, sentence_to_id


def save_sentence_catalog(sentence_list, path=SENTENCES_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(sentence_list, f, indent=2)


def load_sentence_catalog(path=SENTENCES_PATH):
    with open(path, "r") as f:
        sentence_list = json.load(f)
    return sentence_list, {g: i for i, g in enumerate(sentence_list)}


def load_raw_split(name, word_to_id, base_dir=BASE, sentence_to_id=None):
    path = os.path.join(base_dir, f"{name}.csv")
    samples = []
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            seq_path = os.path.join(base_dir, "sequences", row["filename"])
            if not os.path.exists(seq_path):
                continue

            raw_seq = np.load(seq_path).astype(np.float32)
            gloss_norm = normalize_gloss_text(row["gloss"])
            labels = encode_gloss(gloss_norm, word_to_id)
            if len(raw_seq) == 0 or len(labels) == 0:
                continue

            if sentence_to_id is not None:
                samples.append((raw_seq, labels, int(sentence_to_id[gloss_norm])))
            else:
                samples.append((raw_seq, labels))
    return samples


def load_split(name, word_to_id, base_dir=BASE):
    scaled = is_v3_scaled_dataset(base_dir)
    return [
        (extract_view_invariant_features(raw_seq, already_v3_scaled=scaled), labels)
        for raw_seq, labels in load_raw_split(name, word_to_id, base_dir)
    ]


def fit_normalization_stats(train_samples):
    values = np.concatenate([item[0] for item in train_samples], axis=0)
    mean = values.mean(axis=0).astype(np.float32)
    std = values.std(axis=0).astype(np.float32)
    std[std < 1e-4] = 1.0
    mean[-4:] = 0.0
    std[-4:] = 1.0
    return mean, std


def save_normalization_stats(stats, path=STATS_PATH):
    mean, std = stats
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, mean=mean, std=std)


def load_normalization_stats(path=STATS_PATH):
    data = np.load(path)
    return data["mean"], data["std"]


def normalize_sequence(seq, stats):
    mean, std = stats
    out = ((seq - mean) / std).astype(np.float32)
    out[:, :-4] = np.clip(out[:, :-4], -8.0, 8.0)
    return out


def augment_raw_sequence(raw_seq, stats, rng, already_v3_scaled=False):
    """Simulate webcam speed, edge trimming, waist-cutoff low hand masking, yaw jitter, and noise."""
    seq = raw_seq.copy()
    # Add 20% horizontal mirror augmentation for dominant-hand & webcam flip robustness.
    if rng.random() < 0.20:
        seq = mirror_raw_sequence(seq)
    T = len(seq)

    # Randomly trim 0-12% leading/trailing idle frames so live tight segments match.
    if T > 36 and rng.random() < 0.45:
        s_trim = int(rng.integers(0, max(1, int(T * 0.12))))
        e_trim = int(rng.integers(0, max(1, int(T * 0.12))))
        if T - e_trim - s_trim >= 24:
            seq = seq[s_trim:T - e_trim]

    # Simulate realistic webcam speeds (fast 1.5s signs to slower 5s signs).
    scale = rng.uniform(0.60, 1.25)
    new_len = max(16, int(round(len(seq) * scale)))
    if new_len != len(seq):
        idx = np.linspace(0, len(seq) - 1, new_len).astype(np.int32)
        seq = seq[idx]

    # Simulate laptop webcam waist cutoff masking low/resting hands below upper chest.
    pose_ok = seq[:, 1629] > 0.5
    if np.any(pose_ok):
        p_xy = seq[:, :99].reshape(len(seq), 33, 3)
        sh_y = (p_xy[:, 11, 1] + p_xy[:, 12, 1]) / 2.0
        head_y = max(float(np.median(np.abs(sh_y[pose_ok] - p_xy[pose_ok, 0, 1]))), 0.06)
        cutoff_y = sh_y + 1.45 * head_y
        chest_y = sh_y + 1.25 * head_y

        drop_low_frames = rng.random() < 0.55
        drop_inactive_hand = rng.random() < 0.35
        for s_col, e_col, flag_col in [(1503, 1566, 1631), (1566, 1629, 1632)]:
            valid = seq[:, flag_col] > 0.5
            if not np.any(valid):
                continue
            wrist_y = seq[:, s_col + 1]  # landmark 0 (wrist) y coordinate
            low_mask = valid & (wrist_y > cutoff_y)
            if drop_low_frames and np.any(low_mask):
                seq[low_mask, s_col:e_col] = 0.0
                seq[low_mask, flag_col] = 0.0
            elif drop_inactive_hand:
                low_ratio = float(np.mean(wrist_y[valid] > chest_y[valid]))
                if low_ratio >= 0.72:
                    seq[:, s_col:e_col] = 0.0
                    seq[:, flag_col] = 0.0

    yaw_jitter = float(rng.uniform(-0.35, 0.35))
    feats = extract_view_invariant_features(
        seq,
        already_v3_scaled=already_v3_scaled,
        yaw_jitter_rad=yaw_jitter,
    )
    x = normalize_sequence(feats, stats)
    x[:, :-4] += rng.normal(0.0, 0.04, size=(len(x), x.shape[1] - 4)).astype(np.float32)

    if len(x) > 24:
        width = int(rng.integers(2, max(3, len(x) // 16)))
        t0 = int(rng.integers(0, len(x) - width))
        x[t0:t0 + width, :-4] = 0.0
    return x


def make_batch(samples):
    batch_size = len(samples)
    max_time = max(len(item[0]) for item in samples)
    max_label = max(len(item[1]) for item in samples)
    feat_dim = samples[0][0].shape[1]

    x_batch = np.zeros((batch_size, max_time, feat_dim), dtype=np.float32)
    y_batch = np.zeros((batch_size, max_label), dtype=np.int32)
    input_lengths = []
    label_lengths = []
    has_sent = len(samples[0]) == 3
    sent_ids = []

    for i, item in enumerate(samples):
        x, y = item[0], item[1]
        x_batch[i, :len(x)] = x
        y_batch[i, :len(y)] = y
        input_lengths.append(get_output_length(len(x)))
        label_lengths.append(len(y))
        if has_sent:
            sent_ids.append(int(item[2]))

    tensors = (
        tf.convert_to_tensor(x_batch),
        tf.convert_to_tensor(y_batch),
        tf.convert_to_tensor(input_lengths, dtype=tf.int32),
        tf.convert_to_tensor(label_lengths, dtype=tf.int32),
    )
    if has_sent:
        return tensors + (tf.convert_to_tensor(sent_ids, dtype=tf.int32),)
    return tensors


def _get_ctc_logits(outputs):
    return outputs["ctc_logits"] if isinstance(outputs, dict) else outputs


def ctc_loss_for_batch(model, batch, training):
    x, labels, input_lengths, label_lengths = batch[:4]
    with tf.device("/CPU:0"):
        logits = _get_ctc_logits(model(x, training=training))
        loss = tf.nn.ctc_loss(
            labels=labels,
            logits=logits,
            label_length=label_lengths,
            logit_length=input_lengths,
            logits_time_major=False,
            blank_index=0,
        )
        return tf.reduce_mean(loss)


def multitask_loss_for_batch(model, batch, num_sentences, training):
    x, labels, input_lengths, label_lengths, sent_ids = batch
    with tf.device("/CPU:0"):
        outputs = model(x, training=training)
        ctc_logits = outputs["ctc_logits"]
        sent_logits = outputs["sentence_logits"]

        ctc_loss = tf.reduce_mean(
            tf.nn.ctc_loss(
                labels=labels,
                logits=ctc_logits,
                label_length=label_lengths,
                logit_length=input_lengths,
                logits_time_major=False,
                blank_index=0,
            )
        )
        one_hot = tf.one_hot(sent_ids, depth=num_sentences, dtype=tf.float32)
        sent_loss = tf.reduce_mean(
            tf.keras.losses.categorical_crossentropy(
                one_hot, sent_logits, from_logits=True, label_smoothing=0.1
            )
        )
        total = ctc_loss + 1.8 * sent_loss
        if model.losses:
            total = total + tf.add_n(model.losses)
        return total, ctc_loss, sent_loss


def decode_logits(logits, input_lengths, beam_width=1):
    """Decode CTC logits where class 0 is the blank token."""
    with tf.device("/CPU:0"):
        if beam_width > 1:
            shifted = tf.concat([logits[:, :, 1:], logits[:, :, :1]], axis=-1)
            decoded, _ = tf.nn.ctc_beam_search_decoder(
                tf.transpose(shifted, [1, 0, 2]),
                input_lengths,
                beam_width=beam_width,
            )
            predictions = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()
            return [
                [int(token) + 1 for token in row if token >= 0]
                for row in predictions
            ]

        decoded, _ = tf.nn.ctc_greedy_decoder(
            tf.transpose(logits, [1, 0, 2]),
            input_lengths,
            blank_index=0,
        )
        predictions = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()
        return [
            [int(token) for token in row if token >= 0]
            for row in predictions
        ]


def decode_batch(model, batch, beam_width=1):
    x, _, input_lengths = batch[:3]
    with tf.device("/CPU:0"):
        logits = _get_ctc_logits(model(x, training=False))
    return decode_logits(logits, input_lengths, beam_width=beam_width)


def prepare_lexicon_tensors(sentence_list, word_to_id):
    encoded = [encode_gloss(g, word_to_id) for g in sentence_list]
    max_l = max(len(y) for y in encoded)
    yb = np.zeros((len(encoded), max_l), dtype=np.int32)
    ll = np.array([len(y) for y in encoded], dtype=np.int32)
    for i, y in enumerate(encoded):
        yb[i, :len(y)] = y
    return tf.convert_to_tensor(yb), tf.convert_to_tensor(ll), encoded


def hybrid_score_sequence(ctc_logits_1, sent_logits_1, input_len, cand_yb, cand_ll):
    """
    Combine length-normalized CTC negative log-likelihood and Sentence Head NLL.
    Lower score is better. Returns (best_idx, confidence, sentence_probs).
    """
    num_cands = int(cand_yb.shape[0])
    with tf.device("/CPU:0"):
        tiled = tf.tile(ctc_logits_1, [num_cands, 1, 1])
        il = tf.fill([num_cands], int(input_len))
        ctc_losses = tf.nn.ctc_loss(
            labels=cand_yb,
            logits=tiled,
            label_length=cand_ll,
            logit_length=il,
            logits_time_major=False,
            blank_index=0,
        ).numpy()

    norm_ctc = ctc_losses / (cand_ll.numpy().astype(np.float32) + 2.0)
    sent_log_probs = tf.nn.log_softmax(sent_logits_1[0]).numpy()
    sent_probs = np.exp(sent_log_probs)
    sent_nll = -sent_log_probs

    combined = 0.45 * norm_ctc + 0.55 * sent_nll
    best_idx = int(np.argmin(combined))

    # Confidence from softmax over negative combined scores
    neg = -combined
    neg -= np.max(neg)
    probs = np.exp(neg)
    probs /= np.sum(probs)
    return best_idx, float(probs[best_idx]), float(sent_probs[best_idx])


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, 1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_token != hyp_token),
                )
            )
        previous = current
    return previous[-1]


def evaluate_split(
    model,
    samples,
    batch_size=BATCH_SIZE,
    beam_width=1,
    lexicon=None,
):
    total_ctc_loss = 0.0
    total_count = 0
    ctc_exact = 0
    total_edits = 0
    total_ref_tokens = 0
    sent_exact = 0
    hybrid_exact = 0
    decoded_pairs = []
    hybrid_pairs = []

    for start in range(0, len(samples), batch_size):
        chunk = samples[start:start + batch_size]
        batch = make_batch(chunk)
        x, labels, input_lengths, label_lengths = batch[:4]

        with tf.device("/CPU:0"):
            outputs = model(x, training=False)
            ctc_logits = _get_ctc_logits(outputs)
            ctc_loss = float(
                tf.reduce_mean(
                    tf.nn.ctc_loss(
                        labels=labels,
                        logits=ctc_logits,
                        label_length=label_lengths,
                        logit_length=input_lengths,
                        logits_time_major=False,
                        blank_index=0,
                    )
                ).numpy()
            )
        preds = decode_logits(ctc_logits, input_lengths, beam_width=beam_width)

        total_ctc_loss += ctc_loss * len(chunk)
        total_count += len(chunk)

        sent_logits = outputs["sentence_logits"] if isinstance(outputs, dict) else None
        for idx_in_chunk, (item, pred) in enumerate(zip(chunk, preds)):
            ref_list = [int(t) for t in item[1]]
            if pred == ref_list:
                ctc_exact += 1
            total_edits += edit_distance(ref_list, pred)
            total_ref_tokens += len(ref_list)
            decoded_pairs.append((ref_list, pred))

            if lexicon is not None and sent_logits is not None and len(item) == 3:
                cand_yb, cand_ll, _ = lexicon
                true_sid = int(item[2])
                pred_sid_only = int(np.argmax(sent_logits[idx_in_chunk].numpy()))
                if pred_sid_only == true_sid:
                    sent_exact += 1
                best_sid, conf, _ = hybrid_score_sequence(
                    ctc_logits[idx_in_chunk:idx_in_chunk + 1],
                    sent_logits[idx_in_chunk:idx_in_chunk + 1],
                    input_lengths[idx_in_chunk],
                    cand_yb,
                    cand_ll,
                )
                if best_sid == true_sid:
                    hybrid_exact += 1
                hybrid_pairs.append((true_sid, best_sid, conf))

    return {
        "loss": total_ctc_loss / max(total_count, 1),
        "exact_matches": ctc_exact,
        "total": total_count,
        "edit_distance": total_edits,
        "ref_tokens": total_ref_tokens,
        "wer": total_edits / max(total_ref_tokens, 1),
        "sent_exact": sent_exact,
        "hybrid_exact": hybrid_exact,
        "hybrid_acc": hybrid_exact / max(total_count, 1),
        "decoded_pairs": decoded_pairs,
        "hybrid_pairs": hybrid_pairs,
    }


def _save_weights_atomic(model, path):
    tmp = path + ".tmp.weights.h5"
    model.save_weights(tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="Train SignSetu ISL v3 Multi-Task CTC model on CPU.")
    parser.add_argument("--dataset", type=str, default=BASE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Warm-start from existing best weights when vocab/sentences are compatible.",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset
    v3_scaled = is_v3_scaled_dataset(dataset_dir)

    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    rng = np.random.default_rng(SEED)

    print("=" * 60)
    print("SIGNSETU ISL MULTI-TASK CTC + SENTENCE TRAINING (CPU)")
    print("=" * 60)

    word_to_id, id_to_token, num_classes = load_vocabulary(dataset_dir)
    sentence_list, sentence_to_id = build_sentence_catalog(dataset_dir)
    save_sentence_catalog(sentence_list, SENTENCES_PATH)
    num_sentences = len(sentence_list)
    print(f"Dataset: {dataset_dir} | v3_scaled={v3_scaled}")
    print(f"CTC classes: {num_classes} | Sentences: {num_sentences} | Feature dim: {FEATURE_DIM}")

    raw_train_1633 = load_raw_split("train", word_to_id, dataset_dir, sentence_to_id)
    raw_train_feats = [
        (extract_view_invariant_features(seq, already_v3_scaled=v3_scaled), y, sid)
        for seq, y, sid in raw_train_1633
    ]
    raw_val_feats = [
        (extract_view_invariant_features(seq, already_v3_scaled=v3_scaled), y, sid)
        for seq, y, sid in load_raw_split("validation", word_to_id, dataset_dir, sentence_to_id)
    ]
    raw_test_feats = [
        (extract_view_invariant_features(seq, already_v3_scaled=v3_scaled), y, sid)
        for seq, y, sid in load_raw_split("test", word_to_id, dataset_dir, sentence_to_id)
    ]

    print(
        f"train: {len(raw_train_feats)} | "
        f"validation: {len(raw_val_feats)} | "
        f"test: {len(raw_test_feats)}"
    )
    if not raw_train_feats or not raw_val_feats:
        raise RuntimeError("Training or validation data is empty.")

    if args.resume and os.path.exists(STATS_PATH):
        prev_stats = load_normalization_stats(STATS_PATH)
        if len(prev_stats["mean"]) == FEATURE_DIM:
            stats = prev_stats
            print("Loaded existing normalization stats for warm-start resume.")
        else:
            stats = fit_normalization_stats(raw_train_feats)
            save_normalization_stats(stats, STATS_PATH)
    else:
        stats = fit_normalization_stats(raw_train_feats)
        save_normalization_stats(stats, STATS_PATH)

    train_eval_samples = [(normalize_sequence(x, stats), y, sid) for x, y, sid in raw_train_feats]
    val_samples = [(normalize_sequence(x, stats), y, sid) for x, y, sid in raw_val_feats]
    test_samples = [(normalize_sequence(x, stats), y, sid) for x, y, sid in raw_test_feats]

    lexicon = prepare_lexicon_tensors(sentence_list, word_to_id)

    from collections import Counter
    sent_counts = Counter(sid for _, _, sid in raw_train_1633)
    # Strongly balance 1-5 clip ISLVT/CSLRT/custom sentences against denser 16-clip classes.
    train_pool = []
    for i, (_, _, sid) in enumerate(raw_train_1633):
        repeats = max(1, min(6, int(round(12.0 / max(sent_counts[sid], 1)))))
        train_pool.extend([i] * repeats)
    train_pool = np.array(train_pool, dtype=np.int32)

    steps_per_epoch = max((len(train_pool) + args.batch_size - 1) // args.batch_size, 1)
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr,
        decay_steps=max(args.epochs * steps_per_epoch, 1),
        alpha=0.05,
    )

    with tf.device("/CPU:0"):
        model = build_isl_multitask_model(
            num_classes=num_classes,
            num_sentences=num_sentences,
            input_dim=FEATURE_DIM,
        )
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    resumed_exact = False
    if args.resume and os.path.exists(BEST_CHECKPOINT_PATH):
        try:
            model.load_weights(BEST_CHECKPOINT_PATH)
            resumed_exact = True
            print(f"Warm-started all layers from {BEST_CHECKPOINT_PATH}")
        except Exception:
            try:
                model.load_weights(BEST_CHECKPOINT_PATH, skip_mismatch=True)
                print(
                    f"Warm-started matching backbone weights from {BEST_CHECKPOINT_PATH} "
                    f"(new vocabulary/classes reinitialized)."
                )
            except Exception as exc:
                print(f"Could not load resume weights ({exc}); training from scratch.")

    print(f"Model parameters: {model.count_params():,}")
    print(f"Batch size: {args.batch_size} | Max epochs: {args.epochs} | Peak LR: {args.lr}")

    baseline = evaluate_split(model, val_samples, args.batch_size, lexicon=lexicon)
    print(
        f"Initial validation CTC loss: {baseline['loss']:.4f} | "
        f"Hybrid Acc: {baseline['hybrid_exact']}/{baseline['total']}",
        flush=True,
    )

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    if resumed_exact:
        best_hybrid_exact = baseline["hybrid_exact"]
        best_val_wer = baseline["wer"]
        best_val_loss = baseline["loss"]
    else:
        best_hybrid_exact = -1
        best_val_wer = float("inf")
        best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(train_pool)
        epoch_loss = 0.0
        epoch_count = 0

        for start in range(0, len(order), args.batch_size):
            idxs = order[start:start + args.batch_size]
            batch_samples = [
                (
                    augment_raw_sequence(raw_train_1633[i][0], stats, rng, already_v3_scaled=v3_scaled),
                    raw_train_1633[i][1],
                    raw_train_1633[i][2],
                )
                for i in idxs
            ]
            batch = make_batch(batch_samples)

            with tf.device("/CPU:0"):
                with tf.GradientTape() as tape:
                    loss, _, _ = multitask_loss_for_batch(model, batch, num_sentences, True)
                gradients = tape.gradient(loss, model.trainable_variables)

            loss_val = float(loss.numpy())
            if not np.isfinite(loss_val):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")

            pairs = [(g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None]
            with tf.device("/CPU:0"):
                clipped, _ = tf.clip_by_global_norm([g for g, _ in pairs], 5.0)
                optimizer.apply_gradients(zip(clipped, [v for _, v in pairs]))

            epoch_loss += loss_val * len(batch_samples)
            epoch_count += len(batch_samples)

        train_loss = epoch_loss / max(epoch_count, 1)
        run_lexicon = (
            (epoch == 1)
            or (epoch == args.epochs)
            or (epoch >= 12 and epoch % 3 == 0)
            or (args.resume and epoch % 2 == 0)
        )
        val_metrics = evaluate_split(
            model, val_samples, args.batch_size, beam_width=1, lexicon=lexicon if run_lexicon else None
        )
        if not run_lexicon:
            # Estimate progress from SentenceHead while skipping expensive full-lexicon CTC scoring.
            with tf.device("/CPU:0"):
                s_hits = 0
                for st_i in range(0, len(val_samples), args.batch_size):
                    ch = val_samples[st_i:st_i + args.batch_size]
                    xb = make_batch(ch)[0]
                    sl = model(xb, training=False)["sentence_logits"].numpy()
                    for row_i, item in enumerate(ch):
                        if int(np.argmax(sl[row_i])) == int(item[2]):
                            s_hits += 1
                val_metrics["sent_exact"] = s_hits

        improved = run_lexicon and (
            val_metrics["hybrid_exact"] > best_hybrid_exact
            or (
                val_metrics["hybrid_exact"] == best_hybrid_exact
                and (
                    val_metrics["wer"] < best_val_wer
                    or (val_metrics["wer"] == best_val_wer and val_metrics["loss"] < best_val_loss)
                )
            )
        )
        if improved:
            best_hybrid_exact = val_metrics["hybrid_exact"]
            best_val_wer = min(best_val_wer, val_metrics["wer"])
            best_val_loss = min(best_val_loss, val_metrics["loss"])
            epochs_no_improve = 0
            _save_weights_atomic(model, BEST_CHECKPOINT_PATH)
            _save_weights_atomic(model, PILOT_CHECKPOINT_PATH)
            marker = " *"
        else:
            epochs_no_improve += 1
            marker = ""

        if epoch == 1 or epoch % 5 == 0 or improved or (
            epochs_no_improve >= args.patience and (epoch >= 45 or args.resume)
        ):
            print(
                f"Epoch {epoch:2d}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val CTC: {val_metrics['loss']:.4f} | "
                f"Val WER: {val_metrics['wer']:.2%} | "
                f"SentHead: {val_metrics['sent_exact']}/{val_metrics['total']} | "
                f"Hybrid: {val_metrics['hybrid_exact']}/{val_metrics['total']}{marker}",
                flush=True,
            )

        if epochs_no_improve >= args.patience and (epoch >= 45 or args.resume):
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
            break

    model.load_weights(BEST_CHECKPOINT_PATH)
    final_train = evaluate_split(model, train_eval_samples, args.batch_size, beam_width=10, lexicon=lexicon)
    final_val = evaluate_split(model, val_samples, args.batch_size, beam_width=10, lexicon=lexicon)
    final_test = evaluate_split(model, test_samples, args.batch_size, beam_width=10, lexicon=lexicon)

    def fmt(ids):
        return " ".join(id_to_token[str(t)] for t in ids) or "<EMPTY>"

    print("\n" + "=" * 60)
    print("FULL TRAINING SET CHECK")
    print("=" * 60)
    print(
        f"CTC Loss: {final_train['loss']:.4f} | "
        f"CTC Exact (beam=10): {final_train['exact_matches']}/{final_train['total']} | "
        f"WER: {final_train['wer']:.2%} | "
        f"Hybrid Exact: {final_train['hybrid_exact']}/{final_train['total']}"
    )

    def _print_source_breakdown(split_name, eval_result):
        csv_path = os.path.join(dataset_dir, f"{split_name}.csv")
        if not os.path.exists(csv_path):
            return
        with open(csv_path, "r", newline="") as f:
            sources = [
                row.get("source", row["filename"].split("_")[0])
                for row in csv.DictReader(f)
                if os.path.exists(os.path.join(dataset_dir, "sequences", row["filename"]))
            ]
        by_src = {}
        for src, (true_sid, hyb_sid, _) in zip(sources, eval_result["hybrid_pairs"]):
            st_rec = by_src.setdefault(src, [0, 0])
            st_rec[1] += 1
            if true_sid == hyb_sid:
                st_rec[0] += 1
        for src, (hit, tot) in sorted(by_src.items()):
            print(f"    Source [{src}]: Hybrid {hit}/{tot} ({hit / max(tot, 1):.1%})")

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS (BEST CHECKPOINT)")
    print("=" * 60)
    print(
        f"CTC Loss: {final_val['loss']:.4f} | "
        f"CTC Exact (beam=10): {final_val['exact_matches']}/{final_val['total']} | "
        f"WER: {final_val['wer']:.2%} | "
        f"SentHead: {final_val['sent_exact']}/{final_val['total']} | "
        f"Hybrid: {final_val['hybrid_exact']}/{final_val['total']}"
    )
    _print_source_breakdown("validation", final_val)
    for i, ((_, ctc_pred), (true_sid, hyb_sid, conf)) in enumerate(
        zip(final_val["decoded_pairs"], final_val["hybrid_pairs"]), 1
    ):
        print(
            f"  Val {i:2d}: TRUE='{sentence_list[true_sid]}' | "
            f"HYBRID='{sentence_list[hyb_sid]}' ({conf:.0%}) | "
            f"CTC='{fmt(ctc_pred)}'"
        )

    print("\n" + "=" * 60)
    print("TEST RESULTS (HELD-OUT CLIPS)")
    print("=" * 60)
    print(
        f"CTC Loss: {final_test['loss']:.4f} | "
        f"CTC Exact (beam=10): {final_test['exact_matches']}/{final_test['total']} | "
        f"WER: {final_test['wer']:.2%} | "
        f"SentHead: {final_test['sent_exact']}/{final_test['total']} | "
        f"Hybrid: {final_test['hybrid_exact']}/{final_test['total']}"
    )
    _print_source_breakdown("test", final_test)
    for i, ((_, ctc_pred), (true_sid, hyb_sid, conf)) in enumerate(
        zip(final_test["decoded_pairs"], final_test["hybrid_pairs"]), 1
    ):
        print(
            f"  Test {i:2d}: TRUE='{sentence_list[true_sid]}' | "
            f"HYBRID='{sentence_list[hyb_sid]}' ({conf:.0%}) | "
            f"CTC='{fmt(ctc_pred)}'"
        )

    print("\nSaved best weights:", BEST_CHECKPOINT_PATH)
    print("Saved normalization stats:", STATS_PATH)
    print("Saved sentence catalog:", SENTENCES_PATH)


if __name__ == "__main__":
    main()
