import numpy as np
import tensorflow as tf

import how2sign_data as data
from signsetu_compare_8k import load_model

CHECKPOINTS = {
    "Original 2K": "signsetu_checkpoints/signsetu_best.weights.h5",
    "8K Pilot": "signsetu_checkpoints/signsetu_8k_pilot_after_100.weights.h5",
}

loss_function = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True,
    reduction="none"
)


def evaluate_pairing(model, sequences, targets):
    dataset = data.make_tf_dataset(
        sequences,
        targets,
        training=False
    )

    total_loss = 0.0
    total_tokens = 0.0

    for keypoints, decoder_inputs, decoder_targets in dataset:
        predictions = model(
            [keypoints, decoder_inputs],
            training=False
        )

        losses = loss_function(
            decoder_targets,
            predictions
        )

        mask = tf.cast(
            decoder_targets != data.PAD_ID,
            tf.float32
        )

        total_loss += float(
            tf.reduce_sum(losses * mask).numpy()
        )

        total_tokens += float(
            tf.reduce_sum(mask).numpy()
        )

    return total_loss / max(total_tokens, 1)


def main():
    print("=" * 60)
    print("SIGNSETU VISUAL-TEXT PAIRING TEST")
    print("=" * 60)

    sequences, targets = data.load_split("validation")

    rng = np.random.default_rng(42)
    order = rng.permutation(len(sequences))

    shuffled_sequences = [
        sequences[i] for i in order
    ]

    for name, checkpoint in CHECKPOINTS.items():
        print(f"\nLoading {name}...")
        model = load_model(checkpoint)

        print("Evaluating correct pairs...")
        correct_loss = evaluate_pairing(
            model, sequences, targets
        )

        print("Evaluating shuffled pairs...")
        shuffled_loss = evaluate_pairing(
            model, shuffled_sequences, targets
        )

        difference = shuffled_loss - correct_loss

        print("\nRESULT:", name)
        print("Correct pairing loss:", round(correct_loss, 4))
        print("Shuffled pairing loss:", round(shuffled_loss, 4))
        print("Loss difference:", round(difference, 4))

        if difference > 0.05:
            print("Interpretation: Visual pairing provides useful signal.")
        elif difference < -0.05:
            print("Interpretation: Shuffled pairing performs better.")
        else:
            print("Interpretation: Little measurable pairing advantage.")

    print("\nPAIRING TEST COMPLETED")


if __name__ == "__main__":
    main()
