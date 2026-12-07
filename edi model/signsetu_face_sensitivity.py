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

print("Loading model...")
model = load_model(CHECKPOINT)

for factor in [1.0, 0.75, 0.50, 0.25, 0.0]:
    print(f"\nFace feature multiplier: {factor}")

    modified = []

    for sequence in sequences:
        x = sequence.copy()
        x[:, 25*3:95*3] *= factor
        modified.append(x)

    loss = evaluate(model, modified, targets)
    print("Validation loss:", round(loss, 4))

print("\nFACE SENSITIVITY TEST COMPLETED")
