import os
import tensorflow as tf

import how2sign_data as data
from signsetu_model import SignSetuModel

MAX_TRAIN_BATCHES = 100
LEARNING_RATE = 0.0003

OLD_CHECKPOINT = "signsetu_checkpoints/signsetu_best.weights.h5"
FINAL_CHECKPOINT = "signsetu_checkpoints/signsetu_8k_pilot_after_100.weights.h5"
BEST_CHECKPOINT = "signsetu_checkpoints/signsetu_8k_pilot_best.weights.h5"

loss_function = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True,
    reduction="none"
)


def calculate_loss(targets, predictions):
    losses = loss_function(targets, predictions)
    mask = tf.cast(tf.not_equal(targets, data.PAD_ID), losses.dtype)
    return tf.reduce_sum(losses * mask), tf.reduce_sum(mask)


def evaluate(model, dataset):
    loss_sum = 0.0
    token_count = 0.0
    correct_count = 0.0

    for keypoints, decoder_inputs, targets in dataset:
        predictions = model(
            [keypoints, decoder_inputs],
            training=False
        )

        batch_loss, batch_tokens = calculate_loss(targets, predictions)
        predicted = tf.argmax(predictions, axis=-1, output_type=tf.int32)
        mask = tf.cast(tf.not_equal(targets, data.PAD_ID), tf.float32)

        loss_sum += float(batch_loss.numpy())
        token_count += float(batch_tokens.numpy())
        correct_count += float(
            tf.reduce_sum(
                tf.cast(tf.equal(predicted, targets), tf.float32) * mask
            ).numpy()
        )

    return (
        loss_sum / max(token_count, 1),
        correct_count / max(token_count, 1)
    )


def main():
    print("=" * 60)
    print("SIGNSETU 8K CONTROLLED PILOT")
    print("=" * 60)

    if not os.path.isfile(OLD_CHECKPOINT):
        raise FileNotFoundError("Original checkpoint not found.")

    print("TensorFlow:", tf.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"))

    train_x, train_y = data.load_split("train")
    val_x, val_y = data.load_split("validation")

    train_ds = data.make_tf_dataset(train_x, train_y, training=True)
    val_ds = data.make_tf_dataset(val_x, val_y)

    model = SignSetuModel()
    model(
        [tf.zeros((1, 20, data.FEATURES)),
         tf.zeros((1, 5), dtype=tf.int32)],
        training=False
    )

    model.load_weights(OLD_CHECKPOINT)
    print("\nOriginal checkpoint loaded.")

    print("\nEvaluating original model on the new validation set...")
    baseline_loss, baseline_accuracy = evaluate(model, val_ds)

    print(f"Baseline validation loss: {baseline_loss:.4f}")
    print(f"Baseline validation accuracy: {baseline_accuracy:.4%}")

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=1.0
    )

    train_loss_sum = 0.0
    train_token_count = 0.0
    completed_batches = 0

    print(f"\nStarting limited training: maximum {MAX_TRAIN_BATCHES} batches")

    for batch_number, batch in enumerate(train_ds, start=1):
        if batch_number > MAX_TRAIN_BATCHES:
            break

        keypoints, decoder_inputs, targets = batch

        with tf.GradientTape() as tape:
            predictions = model(
                [keypoints, decoder_inputs],
                training=True
            )
            batch_loss, batch_tokens = calculate_loss(targets, predictions)
            mean_loss = batch_loss / tf.maximum(batch_tokens, 1.0)

        gradients = tape.gradient(mean_loss, model.trainable_variables)
        pairs = [
            (g, v) for g, v in zip(gradients, model.trainable_variables)
            if g is not None
        ]
        optimizer.apply_gradients(pairs)

        train_loss_sum += float(batch_loss.numpy())
        train_token_count += float(batch_tokens.numpy())
        completed_batches = batch_number

        if batch_number % 25 == 0:
            print(
                f"Training batch {batch_number}/{MAX_TRAIN_BATCHES} | "
                f"loss: {train_loss_sum / max(train_token_count, 1):.4f}"
            )

    train_loss = train_loss_sum / max(train_token_count, 1)

    print("\nTraining batches completed:", completed_batches)
    print(f"Pilot training loss: {train_loss:.4f}")

    print("\nEvaluating on the complete validation set...")
    after_loss, after_accuracy = evaluate(model, val_ds)

    print(f"After-pilot validation loss: {after_loss:.4f}")
    print(f"After-pilot validation accuracy: {after_accuracy:.4%}")

    os.makedirs("signsetu_checkpoints", exist_ok=True)
    model.save_weights(FINAL_CHECKPOINT)

    with open(
        "signsetu_checkpoints/signsetu_8k_pilot_results.txt", "w"
    ) as f:
        f.write(f"Baseline validation loss: {baseline_loss}\n")
        f.write(f"Baseline validation accuracy: {baseline_accuracy}\n")
        f.write(f"Pilot training loss: {train_loss}\n")
        f.write(f"After-pilot validation loss: {after_loss}\n")
        f.write(f"After-pilot validation accuracy: {after_accuracy}\n")
        f.write(f"Training batches completed: {completed_batches}\n")

    if after_loss < baseline_loss:
        model.save_weights(BEST_CHECKPOINT)
        print("\nValidation improved. Separate 8K pilot checkpoint saved.")
    else:
        print("\nValidation did not improve. No 8K best checkpoint promoted.")

    print("\nOriginal 2K checkpoint was not modified.")
    print("Pilot weights:", FINAL_CHECKPOINT)
    print("Results: signsetu_checkpoints/signsetu_8k_pilot_results.txt")


if __name__ == "__main__":
    main()
