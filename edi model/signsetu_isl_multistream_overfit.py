
import os
import numpy as np
import tensorflow as tf

# Reuse the existing dataset and normalization pipeline.
source = open("signsetu_isl_train_cpu.py").read()
setup = source.split("# Baseline validation loss")[0]

ns = {}
exec(compile(setup, "signsetu_isl_train_cpu.py", "exec"), ns)

from signsetu_isl_multistream_model import build_isl_multistream_model

# Exactly the same four recordings as the earlier experiment.
samples = ns["train_samples"][:4]
batch = ns["make_batch"](samples)

with tf.device("/CPU:0"):
    model = build_isl_multistream_model(
        num_classes=ns["num_classes"]
    )

optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

print("\nMULTI-STREAM OVERFIT TEST")
print("Recordings:", len(samples))
print("Parameters:", f"{model.count_params():,}")
print("Training updates: 150")

for step in range(150):
    with tf.device("/CPU:0"):
        with tf.GradientTape() as tape:
            x, labels, input_lengths, label_lengths = batch

            logits = model(x, training=True)

            loss = tf.nn.ctc_loss(
                labels=labels,
                logits=logits,
                label_length=label_lengths,
                logit_length=input_lengths,
                logits_time_major=False,
                blank_index=0
            )

            loss = tf.reduce_mean(loss)

        gradients = tape.gradient(
            loss, model.trainable_variables
        )

        optimizer.apply_gradients([
            (g, v)
            for g, v in zip(gradients, model.trainable_variables)
            if g is not None
        ])

    if (step + 1) % 20 == 0:
        print(
            f"Update {step + 1}/150"
            f" | Loss: {float(loss.numpy()):.4f}"
        )

# Save to a NEW checkpoint.
checkpoint_dir = "signsetu_isl_checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

checkpoint_path = os.path.join(
    checkpoint_dir,
    "isl_multistream_overfit_150_updates.weights.h5"
)

model.save_weights(checkpoint_path)

# Decode all four recordings.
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

def words(token_ids):
    return " ".join(
        id_to_token[str(int(t))]
        for t in token_ids
        if int(t) >= 0
    )

exact = 0

print("\nFINAL PREDICTIONS")

for i, (_, reference) in enumerate(samples):
    predicted = [
        int(t) for t in predictions[i] if t >= 0
    ]

    expected_text = words(reference)
    predicted_text = words(predicted)

    if predicted == [int(t) for t in reference]:
        exact += 1

    print(f"\nRecording {i + 1}")
    print("Expected :", expected_text)
    print("Predicted:", predicted_text)

print("\nEXACT MATCHES:", exact, "/", len(samples))
print("Checkpoint:", checkpoint_path)
print("EXPERIMENT COMPLETE")
