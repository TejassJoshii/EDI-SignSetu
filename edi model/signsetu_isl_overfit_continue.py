import os
import tensorflow as tf

source = open("signsetu_isl_train_cpu.py").read()
setup = source.split("# Short training pilot")[0]

ns = {}
exec(compile(setup, "signsetu_isl_train_cpu.py", "exec"), ns)

model = ns["model"]
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
make_batch = ns["make_batch"]
loss_fn = ns["ctc_loss_for_batch"]

model.load_weights("signsetu_isl_checkpoints/isl_ctc_overfit_test.weights.h5")
print("Loaded existing 50-update checkpoint.")

batch = make_batch(ns["train_samples"][:4])

print("\nFOUR-RECORDING OVERFIT TEST")
print("Continuing from 50-update checkpoint")
print("Training updates: 100")

for step in range(100):
    with tf.device("/CPU:0"):
        with tf.GradientTape() as tape:
            loss = loss_fn(model, batch, True)

        gradients = tape.gradient(loss, model.trainable_variables)
        pairs = [(g, v) for g, v in zip(
            gradients, model.trainable_variables
        ) if g is not None]

        if not bool(tf.math.is_finite(loss).numpy()):
            raise RuntimeError("Non-finite loss detected.")

        gradients, variables = zip(*pairs)
        gradients, _ = tf.clip_by_global_norm(gradients, 5.0)
        optimizer.apply_gradients(zip(gradients, variables))

    if (step + 1) % 20 == 0:
        print(f"Update {step + 1}/100 | Loss: {loss.numpy():.4f}")

os.makedirs("signsetu_isl_checkpoints", exist_ok=True)
model.save_weights(
    "signsetu_isl_checkpoints/isl_ctc_overfit_150_updates.weights.h5"
)

print("\nOVERFIT TEST PREDICTIONS")

x, labels, input_lengths, label_lengths = batch
logits = model(x, training=False)

decoded, _ = tf.nn.ctc_greedy_decoder(
    tf.transpose(logits, [1, 0, 2]),
    input_lengths,
    blank_index=0
)

predictions = tf.sparse.to_dense(
    decoded[0], default_value=-1
).numpy()

id_to_token = ns["vocab_data"]["id_to_token"]

for i, (_, reference) in enumerate(ns["train_samples"][:4]):
    predicted = [int(t) for t in predictions[i] if t >= 0]

    print("\nExpected:", " ".join(id_to_token[str(t)] for t in reference))
    print("Predicted:", " ".join(id_to_token[str(t)] for t in predicted) or "<EMPTY>")

print("\nSeparate overfit checkpoint saved.")
