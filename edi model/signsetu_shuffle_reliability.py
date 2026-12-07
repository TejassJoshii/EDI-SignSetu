import numpy as np
import tensorflow as tf

import how2sign_data as data
from signsetu_compare_8k import load_model

CHECKPOINT = "signsetu_checkpoints/signsetu_8k_pilot_after_100.weights.h5"

loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True,
    reduction="none"
)

def evaluate(model, sequences, targets):
    ds = data.make_tf_dataset(sequences, targets, training=False)
    total_loss = 0.0
    total_tokens = 0.0

    for x, decoder_in, decoder_out in ds:
        logits = model([x, decoder_in], training=False)
        losses = loss_fn(decoder_out, logits)
        mask = tf.cast(decoder_out != data.PAD_ID, tf.float32)
        total_loss += float(tf.reduce_sum(losses * mask).numpy())
        total_tokens += float(tf.reduce_sum(mask).numpy())

    return total_loss / max(total_tokens, 1)

print("Loading validation data...")
sequences, targets = data.load_split("validation")

print("Loading 8K pilot...")
model = load_model(CHECKPOINT)

correct = evaluate(model, sequences, targets)
print("\nCorrect pairing loss:", round(correct, 4))

differences = []

for seed in range(5):
    rng = np.random.default_rng(seed + 100)
    order = rng.permutation(len(sequences))
    shuffled = [sequences[i] for i in order]

    loss = evaluate(model, shuffled, targets)
    difference = loss - correct
    differences.append(difference)

    print(
        f"Shuffle {seed + 1}: loss={loss:.4f} | "
        f"difference={difference:+.4f}"
    )

print("\nAVERAGE SHUFFLE DIFFERENCE:", round(float(np.mean(differences)), 4))
print("MINIMUM DIFFERENCE:", round(float(np.min(differences)), 4))
print("MAXIMUM DIFFERENCE:", round(float(np.max(differences)), 4))
print("Positive differences:", sum(x > 0 for x in differences), "/ 5")
print("\nTEST COMPLETED")
