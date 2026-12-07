import os
import numpy as np
import tensorflow as tf

from signsetu_model import SignSetuModel
import how2sign_data as data

CHECKPOINT_PATH = "signsetu_checkpoints/signsetu_best.weights.h5"

NUM_EXAMPLES = 5
MAX_NEW_TOKENS = 80

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3


def load_model():

    print("\nLoading SignSetu model...")

    model = SignSetuModel()

    # Build model layers before loading saved weights.
    sample_keypoints = tf.zeros((1, 20, 411), dtype=tf.float32)
    sample_tokens = tf.zeros((1, 5), dtype=tf.int32)

    model(
        [sample_keypoints, sample_tokens],
        training=False
    )

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(CHECKPOINT_PATH)

    model.load_weights(CHECKPOINT_PATH)

    print("Best checkpoint loaded successfully!")
    print("Model parameters:", model.count_params())

    return model


def generate_translation(model, sequence):

    keypoints = tf.convert_to_tensor(
        sequence[np.newaxis, :, :],
        dtype=tf.float32
    )

    decoder_tokens = tf.constant([[BOS_ID]], dtype=tf.int32)

    generated_ids = []

    for _ in range(MAX_NEW_TOKENS):

        logits = model(
            [keypoints, decoder_tokens],
            training=False
        )

        next_logits = logits[0, -1, :].numpy().copy()

        # PAD and BOS must not be generated as ordinary output tokens.
        next_logits[PAD_ID] = -np.inf
        next_logits[BOS_ID] = -np.inf

        next_id = int(np.argmax(next_logits))

        if next_id == EOS_ID:
            break

        generated_ids.append(next_id)

        decoder_tokens = tf.concat(
            [
                decoder_tokens,
                tf.constant([[next_id]], dtype=tf.int32)
            ],
            axis=1
        )

    return data.tokenizer.decode(generated_ids)


def main():

    print("=" * 55)
    print("SIGNSETU INFERENCE ENGINE")
    print("=" * 55)

    print("TensorFlow:", tf.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"))

    model = load_model()

    test_sequences, test_targets = data.load_split("test")

    print("\nTesting", min(NUM_EXAMPLES, len(test_sequences)), "unseen clips")

    for index in range(min(NUM_EXAMPLES, len(test_sequences))):

        print("\n" + "=" * 55)
        print("TEST CLIP", index + 1)

        prediction = generate_translation(
            model,
            test_sequences[index]
        )

        reference = data.tokenizer.decode(
            test_targets[index][1:-1].tolist()
        )

        print("\nREFERENCE:")
        print(reference)

        print("\nPREDICTION:")
        print(prediction if prediction.strip() else "[EMPTY OUTPUT]")

    print("\n" + "=" * 55)
    print("INITIAL INFERENCE TEST COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
