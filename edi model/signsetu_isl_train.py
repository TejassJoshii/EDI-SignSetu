import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from signsetu_isl_model import build_isl_model

BASE = "isl_dataset"
BATCH_SIZE = 4
MAX_TRAIN_BATCHES = 10
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 60)
print("SIGNSETU ISL CTC TRAINING PILOT")
print("=" * 60)

# Load vocabulary
with open(os.path.join(BASE, "gloss_vocabulary.json"), "r") as f:
    vocab_data = json.load(f)

print("Vocabulary file loaded.")

# Load the actual token-to-ID mapping.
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

num_classes = max(int(v) for v in word_to_id.values()) + 1
print("CTC classes:", num_classes)

def encode_gloss(gloss):
    words = str(gloss).strip().split()
    return [int(word_to_id[w]) for w in words if w in word_to_id]

def load_split(name):
    path = os.path.join(BASE, f"{name}.csv")
    df = pd.read_csv(path)

    samples = []
    for _, row in df.iterrows():
        seq_path = os.path.join(BASE, "sequences", row["filename"])
        if not os.path.exists(seq_path):
            continue

        sequence = np.load(seq_path).astype(np.float32)
        labels = encode_gloss(row["gloss"])

        if len(sequence) == 0 or len(labels) == 0:
            continue

        samples.append((sequence, labels))

    print(f"{name}: {len(samples)} usable recordings")
    return samples

train_samples = load_split("train")
val_samples = load_split("validation")

if not train_samples or not val_samples:
    raise RuntimeError("Training or validation data is empty.")

# Fit normalization using training data only.
# Each landmark group is normalized only on frames where it is detected.
GROUPS = [
    (0, 99, 0),
    (99, 1503, 1),
    (1503, 1566, 2),
    (1566, 1629, 3),
]

stats = {}
for start, end, flag_index in GROUPS:
    detected_frames = [
        seq[seq[:, 1629 + flag_index] > 0.5, start:end]
        for seq, _ in train_samples
    ]
    detected_frames = [x for x in detected_frames if len(x)]

    if detected_frames:
        values = np.concatenate(detected_frames, axis=0)
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std[std < 1e-6] = 1.0
    else:
        mean = np.zeros(end - start, dtype=np.float32)
        std = np.ones(end - start, dtype=np.float32)

    stats[(start, end, flag_index)] = (mean, std)

def normalize_sequence(seq):
    seq = seq.copy()
    for (start, end, flag_index), (mean, std) in stats.items():
        present = seq[:, 1629 + flag_index] > 0.5
        seq[present, start:end] = (
            seq[present, start:end] - mean
        ) / std
        seq[~present, start:end] = 0.0
    return seq

train_samples = [
    (normalize_sequence(x), y) for x, y in train_samples
]
val_samples = [
    (normalize_sequence(x), y) for x, y in val_samples
]

def make_batch(samples):
    batch_size = len(samples)
    max_time = max(len(x) for x, _ in samples)
    max_label = max(len(y) for _, y in samples)

    x_batch = np.zeros((batch_size, max_time, 1633), dtype=np.float32)
    y_batch = np.zeros((batch_size, max_label), dtype=np.int32)
    input_lengths = []
    label_lengths = []

    for i, (x, y) in enumerate(samples):
        x_batch[i, :len(x)] = x
        y_batch[i, :len(y)] = y
        input_lengths.append((len(x) + 1) // 2)
        label_lengths.append(len(y))

    return (
        tf.convert_to_tensor(x_batch),
        tf.convert_to_tensor(y_batch),
        tf.convert_to_tensor(input_lengths, dtype=tf.int32),
        tf.convert_to_tensor(label_lengths, dtype=tf.int32),
    )

def ctc_loss_for_batch(model, batch, training):
    x, labels, input_lengths, label_lengths = batch
    logits = model(x, training=training)

    loss = tf.nn.ctc_loss(
        labels=labels,
        logits=logits,
        label_length=label_lengths,
        logit_length=input_lengths,
        logits_time_major=False,
        blank_index=0,
    )
    return tf.reduce_mean(loss)

model = build_isl_model(num_classes=num_classes)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

print("\nModel parameters:", f"{model.count_params():,}")
print("Batch size:", BATCH_SIZE)
print("Pilot training batches:", MAX_TRAIN_BATCHES)

# Baseline validation loss
val_batch = make_batch(val_samples[:BATCH_SIZE])
baseline_loss = ctc_loss_for_batch(model, val_batch, False).numpy()
print(f"\nInitial validation batch loss: {baseline_loss:.4f}")

# Short training pilot
losses = []
for batch_number in range(MAX_TRAIN_BATCHES):
    start = (batch_number * BATCH_SIZE) % len(train_samples)
    batch_samples = train_samples[start:start + BATCH_SIZE]

    if len(batch_samples) < BATCH_SIZE:
        batch_samples += train_samples[:BATCH_SIZE - len(batch_samples)]

    batch = make_batch(batch_samples)

    with tf.GradientTape() as tape:
        loss = ctc_loss_for_batch(model, batch, True)

    gradients = tape.gradient(loss, model.trainable_variables)
    gradients_and_vars = [
        (g, v) for g, v in zip(gradients, model.trainable_variables)
        if g is not None
    ]
    optimizer.apply_gradients(gradients_and_vars)

    losses.append(float(loss.numpy()))

    if (batch_number + 1) % 2 == 0:
        print(
            f"Training batch {batch_number + 1}/{MAX_TRAIN_BATCHES}"
            f" | Loss: {losses[-1]:.4f}"
        )

final_val_loss = ctc_loss_for_batch(model, val_batch, False).numpy()

print("\n" + "=" * 60)
print("PILOT RESULTS")
print("=" * 60)
print(f"Initial validation loss: {baseline_loss:.4f}")
print(f"Final training loss: {losses[-1]:.4f}")
print(f"Final validation batch loss: {final_val_loss:.4f}")
print(f"Validation loss change: {final_val_loss - baseline_loss:.4f}")
print("Pilot completed. No checkpoint saved.")
