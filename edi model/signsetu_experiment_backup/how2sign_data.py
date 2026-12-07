
import os
import numpy as np
import pandas as pd
import sentencepiece as spm
import tensorflow as tf

# ==========================================
# SIGNSETU DATA LOADER CONFIGURATION
# ==========================================

DATASET_DIR = "how2sign_dataset_8k"
SEQUENCE_DIR = os.path.join(DATASET_DIR, "sequences")
SPLIT_DIR = os.path.join(DATASET_DIR, "splits")

TOKENIZER_PATH = "signsetu_bpe.model"

MIN_FRAMES = 10
MAX_FRAMES = 512
MAX_TARGET_LENGTH = 256

BATCH_SIZE = 4
FEATURES = 411

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3


# ==========================================
# LOAD TOKENIZER
# ==========================================

tokenizer = spm.SentencePieceProcessor(
    model_file=TOKENIZER_PATH
)


# ==========================================
# PREPARE INPUT SEQUENCE
# ==========================================

def prepare_sequence(filename):

    filepath = os.path.join(SEQUENCE_DIR, filename)
    sequence = np.load(filepath).astype(np.float32)

    if sequence.ndim != 2 or sequence.shape[1] != FEATURES:
        raise ValueError(
            f"Unexpected sequence shape: {sequence.shape}"
        )

    if not np.isfinite(sequence).all():
        raise ValueError("Sequence contains invalid values")

    if len(sequence) < MIN_FRAMES:
        return None

    # Uniformly downsample long sequences.
    if len(sequence) > MAX_FRAMES:
        indices = np.linspace(
            0,
            len(sequence) - 1,
            MAX_FRAMES
        ).astype(np.int32)

        sequence = sequence[indices]

    return sequence


# ==========================================
# PREPARE ENGLISH TARGET
# ==========================================

def prepare_target(sentence):

    token_ids = tokenizer.encode(str(sentence))

    token_ids = [BOS_ID] + token_ids + [EOS_ID]

    if len(token_ids) > MAX_TARGET_LENGTH:
        return None

    return np.array(token_ids, dtype=np.int32)


# ==========================================
# LOAD DATA SPLIT
# ==========================================

def load_split(split_name):

    filepath = os.path.join(
        SPLIT_DIR,
        split_name + ".csv"
    )

    df = pd.read_csv(filepath)

    sequences = []
    targets = []
    kept_rows = 0
    skipped_rows = 0

    print(f"\nLoading {split_name} data...")

    for _, row in df.iterrows():

        sequence = prepare_sequence(row["filename"])

        target = prepare_target(row["sentence"])

        if sequence is None or target is None:
            skipped_rows += 1
            continue

        sequences.append(sequence)
        targets.append(target)

        kept_rows += 1

    print("Original clips:", len(df))
    print("Usable clips:", kept_rows)
    print("Skipped clips:", skipped_rows)

    return sequences, targets


# ==========================================
# CREATE TENSORFLOW DATASET
# ==========================================

def make_tf_dataset(sequences, targets, training=False):

    def generator():

        for sequence, target in zip(sequences, targets):

            yield (
                sequence,
                target[:-1],
                target[1:]
            )

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(
                shape=(None, FEATURES),
                dtype=tf.float32
            ),
            tf.TensorSpec(
                shape=(None,),
                dtype=tf.int32
            ),
            tf.TensorSpec(
                shape=(None,),
                dtype=tf.int32
            )
        )
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=min(len(sequences), 500),
            reshuffle_each_iteration=True
        )

    dataset = dataset.padded_batch(
        BATCH_SIZE,
        padded_shapes=(
            [None, FEATURES],
            [None],
            [None]
        ),
        padding_values=(
            np.float32(0),
            np.int32(PAD_ID),
            np.int32(PAD_ID)
        ),
        drop_remainder=False
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


# ==========================================
# MAIN TEST
# ==========================================

def main():

    print("=" * 50)
    print("SIGNSETU DATA LOADER TEST")
    print("=" * 50)

    print("TensorFlow:", tf.__version__)
    print("GPU devices:", tf.config.list_physical_devices("GPU"))
    print("Tokenizer vocabulary:", tokenizer.get_piece_size())

    train_x, train_y = load_split("train")
    val_x, val_y = load_split("validation")
    test_x, test_y = load_split("test")

    print("\nCreating TensorFlow datasets...")

    train_ds = make_tf_dataset(
        train_x, train_y, training=True
    )

    val_ds = make_tf_dataset(
        val_x, val_y
    )

    test_ds = make_tf_dataset(
        test_x, test_y
    )

    print("\nChecking one training batch...")

    for inputs, decoder_inputs, decoder_targets in train_ds.take(1):

        print("Input shape:", inputs.shape)
        print("Decoder input shape:", decoder_inputs.shape)
        print("Decoder target shape:", decoder_targets.shape)

        print(
            "All input values finite:",
            bool(tf.reduce_all(tf.math.is_finite(inputs)).numpy())
        )

        print("Batch preparation successful!")

    print("\nDataset preparation completed!")
    print("Training batches:", (len(train_x) + BATCH_SIZE - 1) // BATCH_SIZE)
    print("Validation batches:", (len(val_x) + BATCH_SIZE - 1) // BATCH_SIZE)
    print("Testing batches:", (len(test_x) + BATCH_SIZE - 1) // BATCH_SIZE)


if __name__ == "__main__":
    main()
