import os
import tensorflow as tf
import numpy as np

source = open("signsetu_isl_train_cpu.py").read()
setup = source.split("# Baseline validation loss")[0]

ns = {}
exec(compile(setup, "signsetu_isl_train_cpu.py", "exec"), ns)

from signsetu_isl_multistream_model import build_isl_multistream_model

samples = ns["train_samples"][:4]
batch = ns["make_batch"](samples)

with tf.device("/CPU:0"):
    model = build_isl_multistream_model(
        num_classes=ns["num_classes"]
    )

optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

print("\nMULTI-STREAM WITH GRADIENT CLIPPING")
print("Recordings:", len(samples))
print("Updates: 150")
print("Global gradient norm limit: 5.0")

for step in range(150):
    with tf.device("/CPU:0"):
        with tf.GradientTape() as tape:
            x, labels, input_lengths, label_lengths = batch

            logits = model(x, training=True)

            loss = tf.reduce_mean(tf.nn.ctc_loss(
                labels=labels,
                logits=logits,
                label_length=label_lengths,
                logit_length=input_lengths,
                logits_time_major=False,
                blank_index=0
            ))

        gradients = tape.gradient(loss, model.trainable_variables)

        pairs = [
            (g, v)
            for g, v in zip(gradients, model.trainable_variables)
            if g is not None
        ]

        if not bool(tf.math.is_finite(loss).numpy()):
            raise RuntimeError("Non-finite loss detected.")

        grads, variables = zip(*pairs)
        clipped_grads, global_norm = tf.clip_by_global_norm(
            grads, 5.0
        )

        optimizer.apply_gradients(zip(clipped_grads, variables))

    if (step + 1) % 20 == 0:
        print(
            f"Update {step + 1}/150"
            f" | Loss: {float(loss.numpy()):.4f}"
            f" | Original gradient norm: {float(global_norm.numpy()):.4f}"
        )

checkpoint_path = (
    "signsetu_isl_checkpoints/"
    "isl_multistream_clipped_150_updates.weights.h5"
)

os.makedirs("signsetu_isl_checkpoints", exist_ok=True)
model.save_weights(checkpoint_path)

logits = model(batch[0], training=False)

decoded, _ = tf.nn.ctc_greedy_decoder(
    tf.transpose(logits, [1, 0, 2]),
    batch[2],
    blank_index=0
)

predictions = tf.sparse.to_dense(
    decoded[0], default_value=-1
).numpy()

id_to_token = ns["vocab_data"]["id_to_token"]

def words(ids):
    return " ".join(
        id_to_token[str(int(t))]
        for t in ids if int(t) >= 0
    ) or "<EMPTY>"

exact = 0

print("\nFINAL PREDICTIONS")

for i, (_, reference) in enumerate(samples):
    predicted = [
        int(t) for t in predictions[i] if t >= 0
    ]

    expected = [int(t) for t in reference]

    if predicted == expected:
        exact += 1

    print("\nRecording", i + 1)
    print("Expected :", words(expected))
    print("Predicted:", words(predicted))

print("\nEXACT MATCHES:", exact, "/", len(samples))
print("Checkpoint:", checkpoint_path)
print("EXPERIMENT COMPLETE")
