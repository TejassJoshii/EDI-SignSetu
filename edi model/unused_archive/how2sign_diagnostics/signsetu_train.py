
import os
import tensorflow as tf

import how2sign_data as data
from signsetu_model import SignSetuModel


# ==========================================
# SIGNSETU TRAINING CONFIGURATION
# ==========================================

EPOCHS = 3
LEARNING_RATE = 0.0003

CHECKPOINT_DIR = "signsetu_checkpoints"
BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "signsetu_best.weights.h5"
)

BEST_LOSS_PATH = os.path.join(
    CHECKPOINT_DIR,
    "best_validation_loss.txt"
)

PAD_ID = data.PAD_ID


# ==========================================
# LOSS FUNCTION
# ==========================================

loss_function = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True,
    reduction="none"
)


def calculate_loss(targets, predictions):

    token_losses = loss_function(targets, predictions)

    mask = tf.cast(
        tf.not_equal(targets, PAD_ID),
        token_losses.dtype
    )

    total_loss = tf.reduce_sum(token_losses * mask)
    total_tokens = tf.reduce_sum(mask)

    return total_loss, total_tokens


# ==========================================
# TRAINING STEP
# ==========================================

def train_step(model, optimizer, keypoints, decoder_inputs, targets):

    with tf.GradientTape() as tape:

        predictions = model(
            [keypoints, decoder_inputs],
            training=True
        )

        total_loss, total_tokens = calculate_loss(
            targets,
            predictions
        )

        loss = total_loss / tf.maximum(total_tokens, 1.0)

    gradients = tape.gradient(
        loss,
        model.trainable_variables
    )

    gradient_pairs = [
        (g, v)
        for g, v in zip(gradients, model.trainable_variables)
        if g is not None
    ]

    optimizer.apply_gradients(gradient_pairs)

    predicted_tokens = tf.argmax(
        predictions,
        axis=-1,
        output_type=tf.int32
    )

    correct = tf.cast(
        tf.equal(predicted_tokens, targets),
        tf.float32
    )

    mask = tf.cast(
        tf.not_equal(targets, PAD_ID),
        tf.float32
    )

    correct_tokens = tf.reduce_sum(correct * mask)

    return total_loss, total_tokens, correct_tokens


# ==========================================
# VALIDATION STEP
# ==========================================

def validation_step(model, keypoints, decoder_inputs, targets):

    predictions = model(
        [keypoints, decoder_inputs],
        training=False
    )

    total_loss, total_tokens = calculate_loss(
        targets,
        predictions
    )

    predicted_tokens = tf.argmax(
        predictions,
        axis=-1,
        output_type=tf.int32
    )

    correct = tf.cast(
        tf.equal(predicted_tokens, targets),
        tf.float32
    )

    mask = tf.cast(
        tf.not_equal(targets, PAD_ID),
        tf.float32
    )

    correct_tokens = tf.reduce_sum(correct * mask)

    return total_loss, total_tokens, correct_tokens


# ==========================================
# TRAINING SYSTEM
# ==========================================

def main():

    print("=" * 60)
    print("SIGNSETU TRAINING SYSTEM")
    print("=" * 60)

    print("TensorFlow:", tf.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"))

    # --------------------------------------
    # LOAD DATA
    # --------------------------------------

    train_sequences, train_targets = data.load_split("train")
    val_sequences, val_targets = data.load_split("validation")

    train_dataset = data.make_tf_dataset(
        train_sequences,
        train_targets,
        training=True
    )

    val_dataset = data.make_tf_dataset(
        val_sequences,
        val_targets,
        training=False
    )

    print("\nTraining samples:", len(train_sequences))
    print("Validation samples:", len(val_sequences))

    # --------------------------------------
    # CREATE AND BUILD MODEL
    # --------------------------------------

    model = SignSetuModel()

    sample_keypoints = tf.zeros(
        (1, 20, data.FEATURES),
        dtype=tf.float32
    )

    sample_tokens = tf.zeros(
        (1, 5),
        dtype=tf.int32
    )

    model(
        [sample_keypoints, sample_tokens],
        training=False
    )

    print("\nModel parameters:", model.count_params())

    # --------------------------------------
    # CHECKPOINT DIRECTORY
    # --------------------------------------

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Load previous best model weights
    if os.path.exists(BEST_MODEL_PATH):

        model.load_weights(BEST_MODEL_PATH)

        print("\n✓ Previous model weights loaded!")

    else:

        print("\nStarting with fresh model weights.")

    # --------------------------------------
    # OPTIMIZER
    # --------------------------------------

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=1.0
    )

    # --------------------------------------
    # LOAD BEST VALIDATION LOSS
    # --------------------------------------

    if os.path.exists(BEST_LOSS_PATH):

        with open(BEST_LOSS_PATH, "r") as file:
            best_validation_loss = float(file.read().strip())

    else:

        # First checkpoint's known validation loss
        best_validation_loss = 4.9022

    print(
        "Previous best validation loss:",
        f"{best_validation_loss:.4f}"
    )

    # --------------------------------------
    # TRAINING
    # --------------------------------------

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch}/{EPOCHS}")
        print("=" * 60)

        train_loss_sum = 0.0
        train_token_count = 0.0
        train_correct_count = 0.0

        # Training batches
        for batch_number, batch in enumerate(train_dataset, start=1):

            keypoints, decoder_inputs, targets = batch

            loss_sum, token_count, correct_count = train_step(
                model,
                optimizer,
                keypoints,
                decoder_inputs,
                targets
            )

            train_loss_sum += float(loss_sum.numpy())
            train_token_count += float(token_count.numpy())
            train_correct_count += float(correct_count.numpy())

            if batch_number % 50 == 0:

                print(
                    f"Training batch {batch_number} | "
                    f"Loss: "
                    f"{train_loss_sum / max(train_token_count, 1):.4f}"
                )

        train_epoch_loss = (
            train_loss_sum / max(train_token_count, 1)
        )

        train_accuracy = (
            train_correct_count / max(train_token_count, 1)
        )

        # ----------------------------------
        # VALIDATION
        # ----------------------------------

        val_loss_sum = 0.0
        val_token_count = 0.0
        val_correct_count = 0.0

        for batch in val_dataset:

            keypoints, decoder_inputs, targets = batch

            loss_sum, token_count, correct_count = validation_step(
                model,
                keypoints,
                decoder_inputs,
                targets
            )

            val_loss_sum += float(loss_sum.numpy())
            val_token_count += float(token_count.numpy())
            val_correct_count += float(correct_count.numpy())

        val_epoch_loss = (
            val_loss_sum / max(val_token_count, 1)
        )

        val_accuracy = (
            val_correct_count / max(val_token_count, 1)
        )

        # ----------------------------------
        # EPOCH SUMMARY
        # ----------------------------------

        print("\nEPOCH SUMMARY")
        print("-" * 40)

        print(f"Training loss: {train_epoch_loss:.4f}")
        print(f"Training accuracy: {train_accuracy:.4%}")
        print(f"Validation loss: {val_epoch_loss:.4f}")
        print(f"Validation accuracy: {val_accuracy:.4%}")

        # ----------------------------------
        # SAVE BEST MODEL
        # ----------------------------------

        if val_epoch_loss < best_validation_loss:

            best_validation_loss = val_epoch_loss

            model.save_weights(BEST_MODEL_PATH)

            with open(BEST_LOSS_PATH, "w") as file:
                file.write(str(best_validation_loss))

            print("\n✓ Improved model checkpoint saved!")

        else:

            print("\nNo validation improvement. Previous best preserved.")

    # --------------------------------------
    # COMPLETED
    # --------------------------------------

    print("\n" + "=" * 60)
    print("SIGNSETU TRAINING COMPLETED")
    print("=" * 60)

    print(
        "Best validation loss:",
        f"{best_validation_loss:.4f}"
    )

    print("Best checkpoint:", BEST_MODEL_PATH)


if __name__ == "__main__":
    main()
