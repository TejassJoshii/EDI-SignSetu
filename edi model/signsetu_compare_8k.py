import os
import numpy as np
import tensorflow as tf

from signsetu_model import SignSetuModel
import how2sign_data as data

CHECKPOINTS = {
    "Original 2K model": "signsetu_checkpoints/signsetu_best.weights.h5",
    "8K pilot model": "signsetu_checkpoints/signsetu_8k_pilot_after_100.weights.h5",
}

NUM_EXAMPLES = 5
MAX_NEW_TOKENS = 80


def load_model(checkpoint):
    model = SignSetuModel()

    model(
        [
            tf.zeros((1, 20, data.FEATURES), dtype=tf.float32),
            tf.zeros((1, 5), dtype=tf.int32),
        ],
        training=False,
    )

    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(checkpoint)

    model.load_weights(checkpoint)
    return model


def generate_translation(model, sequence):
    keypoints = tf.convert_to_tensor(
        sequence[np.newaxis, :, :],
        dtype=tf.float32,
    )

    decoder_tokens = tf.constant([[data.BOS_ID]], dtype=tf.int32)
    generated_ids = []

    for _ in range(MAX_NEW_TOKENS):
        logits = model(
            [keypoints, decoder_tokens],
            training=False,
        )

        next_logits = logits[0, -1, :].numpy().copy()
        next_logits[data.PAD_ID] = -np.inf
        next_logits[data.BOS_ID] = -np.inf

        next_id = int(np.argmax(next_logits))

        if next_id == data.EOS_ID:
            break

        generated_ids.append(next_id)
        decoder_tokens = tf.concat(
            [decoder_tokens, tf.constant([[next_id]], dtype=tf.int32)],
            axis=1,
        )

    return data.tokenizer.decode(generated_ids)


def main():
    print("=" * 65)
    print("SIGNSETU: ORIGINAL 2K vs EXPANDED 8K PILOT")
    print("=" * 65)

    val_sequences, val_targets = data.load_split("validation")
    count = min(NUM_EXAMPLES, len(val_sequences))

    models = {}

    for name, path in CHECKPOINTS.items():
        print(f"\nLoading {name}...")
        models[name] = load_model(path)
        print("Loaded successfully.")

    for i in range(count):
        reference = data.tokenizer.decode(
            val_targets[i][1:-1].tolist()
        )

        print("\n" + "=" * 65)
        print(f"VALIDATION CLIP {i + 1}")
        print("\nREFERENCE:")
        print(reference)

        for name, model in models.items():
            prediction = generate_translation(
                model,
                val_sequences[i],
            )

            print(f"\n{name} PREDICTION:")
            print(prediction if prediction.strip() else "[EMPTY OUTPUT]")

    print("\n" + "=" * 65)
    print("COMPARISON COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
