import os
import numpy as np
import tensorflow as tf

from signsetu_isl_model import FEATURE_DIM, build_isl_model
from signsetu_isl_train_v3_cpu import (
    BASE,
    load_vocabulary,
    load_split,
    fit_normalization_stats,
    normalize_sequence,
    make_batch,
    ctc_loss_for_batch,
    decode_batch,
)

CHECKPOINT = "signsetu_isl_checkpoints_v3/isl_ctc_v3_overfit_150_updates.weights.h5"
UPDATES = 200
LEARNING_RATE = 0.002
SEED = 42


def main():
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    word_to_id, id_to_token, num_classes = load_vocabulary(BASE)
    raw_train = load_split("train", word_to_id, BASE)
    stats = fit_normalization_stats(raw_train)
    samples = [(normalize_sequence(x, stats), y) for x, y in raw_train[:4]]

    unk_id = int(word_to_id["<UNK>"])
    for i, (_, labels) in enumerate(samples):
        if unk_id in labels:
            raise RuntimeError(f"Recording {i + 1} contains an unknown training label.")

    batch = make_batch(samples)
    _, _, input_lengths, label_lengths = batch
    if not bool(tf.reduce_all(input_lengths >= label_lengths).numpy()):
        raise RuntimeError("Invalid CTC input/label lengths.")

    with tf.device("/CPU:0"):
        model = build_isl_model(num_classes=num_classes)
        optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    print("\nV3 FOUR-RECORDING OVERFIT TEST")
    print("Training updates:", UPDATES)
    initial_loss = float(ctc_loss_for_batch(model, batch, False).numpy())
    print(f"Initial loss: {initial_loss:.4f}")

    for step in range(1, UPDATES + 1):
        with tf.device("/CPU:0"):
            with tf.GradientTape() as tape:
                loss = ctc_loss_for_batch(model, batch, True)
            gradients = tape.gradient(loss, model.trainable_variables)

            loss_val = float(loss.numpy())
            if not np.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss at update {step}")

            pairs = [(g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None]
            clipped, _ = tf.clip_by_global_norm([g for g, _ in pairs], 5.0)
            optimizer.apply_gradients(zip(clipped, [v for _, v in pairs]))

        if step % 50 == 0:
            print(f"Update {step}/{UPDATES} | Loss: {loss_val:.4f}")

    final_loss = float(ctc_loss_for_batch(model, batch, False).numpy())
    predictions = decode_batch(model, batch)

    exact = 0
    print("\nV3 OVERFIT PREDICTIONS")
    for i, ((_, reference), predicted) in enumerate(zip(samples, predictions), 1):
        expected_text = " ".join(id_to_token[str(int(t))] for t in reference)
        predicted_text = " ".join(id_to_token[str(int(t))] for t in predicted) or "<EMPTY>"
        if predicted == reference:
            exact += 1
        print(f"Recording {i}: Expected='{expected_text}' | Predicted='{predicted_text}'")

    os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
    model.save_weights(CHECKPOINT)

    print(f"\nInitial loss: {initial_loss:.4f}")
    print(f"Final loss: {final_loss:.4f}")
    print(f"Exact matches: {exact} / 4")
    print("Checkpoint saved:", CHECKPOINT)


if __name__ == "__main__":
    main()
