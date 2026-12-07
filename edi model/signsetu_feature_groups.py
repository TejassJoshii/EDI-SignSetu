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


def retain_groups(sequence, groups):
    result = np.zeros_like(sequence)

    for start, end in groups:
        result[:, start * 3:end * 3] = sequence[:, start * 3:end * 3]

    return result


print("Loading validation data...")
sequences, targets = data.load_split("validation")

print("Loading 8K pilot...")
model = load_model(CHECKPOINT)

experiments = {
    "Original": None,
    "Hands only": [(95, 137)],
    "Body and hands": [(0, 25), (95, 137)],
    "Face and hands": [(25, 95), (95, 137)],
}

for name, groups in experiments.items():
    print("\nTesting:", name)

    if groups is None:
        modified = sequences
    else:
        modified = [
            retain_groups(sequence, groups)
            for sequence in sequences
        ]

    loss = evaluate(model, modified, targets)
    print("Validation loss:", round(loss, 4))

print("\nFEATURE GROUP TEST COMPLETED")
