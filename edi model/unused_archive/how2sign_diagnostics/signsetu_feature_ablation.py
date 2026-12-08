import numpy as np
import tensorflow as tf

import how2sign_data as data
from signsetu_compare_8k import load_model

CHECKPOINT = "signsetu_checkpoints/signsetu_8k_pilot_after_100.weights.h5"

LOSS = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True,
    reduction="none"
)

def evaluate(model, sequences, targets):
    ds = data.make_tf_dataset(sequences, targets, training=False)
    total_loss = 0.0
    total_tokens = 0.0

    for keypoints, decoder_in, decoder_out in ds:
        logits = model([keypoints, decoder_in], training=False)
        losses = LOSS(decoder_out, logits)
        mask = tf.cast(decoder_out != data.PAD_ID, tf.float32)

        total_loss += float(tf.reduce_sum(losses * mask).numpy())
        total_tokens += float(tf.reduce_sum(mask).numpy())

    return total_loss / max(total_tokens, 1)


print("=" * 55)
print("SIGNSETU FEATURE ABLATION TEST")
print("=" * 55)

sequences, targets = data.load_split("validation")
model = load_model(CHECKPOINT)

experiments = {
    "Original": None,
    "Without body": (0, 25),
    "Without face": (25, 95),
    "Without left hand": (95, 116),
    "Without right hand": (116, 137),
    "Without both hands": (95, 137),
}

for name, feature_range in experiments.items():
    print("\nTesting:", name)

    if feature_range is None:
        modified = sequences
    else:
        modified = []

        for sequence in sequences:
            x = sequence.copy()
            x[:, feature_range[0]*3:feature_range[1]*3] = 0
            modified.append(x)

    loss = evaluate(model, modified, targets)
    print("Validation loss:", round(loss, 4))

print("\nFEATURE ABLATION TEST COMPLETED")
