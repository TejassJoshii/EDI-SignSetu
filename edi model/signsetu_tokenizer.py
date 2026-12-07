
import os
import pandas as pd
import sentencepiece as spm

# ==========================================
# SIGNSETU - BPE TOKENIZER
# ==========================================

DATASET_DIR = "how2sign_dataset_2k"
SPLIT_DIR = os.path.join(DATASET_DIR, "splits")

TRAIN_FILE = os.path.join(SPLIT_DIR, "train.csv")
VAL_FILE = os.path.join(SPLIT_DIR, "validation.csv")
TEST_FILE = os.path.join(SPLIT_DIR, "test.csv")

OUTPUT_PREFIX = "signsetu_bpe"
VOCAB_SIZE = 800


def main():

    print("=" * 50)
    print("SIGNSETU TOKENIZER TRAINING")
    print("=" * 50)

    # Load training sentences only
    train_df = pd.read_csv(TRAIN_FILE)

    sentences = (
        train_df["sentence"]
        .astype(str)
        .str.strip()
        .tolist()
    )

    # Create temporary training text
    temp_file = "signsetu_tokenizer_train.txt"

    with open(temp_file, "w", encoding="utf-8") as file:
        for sentence in sentences:
            file.write(sentence + "\n")

    print("Training sentences:", len(sentences))
    print("Target vocabulary size:", VOCAB_SIZE)

    # Train SentencePiece BPE
    spm.SentencePieceTrainer.train(
        input=temp_file,
        model_prefix=OUTPUT_PREFIX,
        model_type="bpe",
        vocab_size=VOCAB_SIZE,
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        hard_vocab_limit=False
    )

    # Load trained tokenizer
    tokenizer = spm.SentencePieceProcessor(
        model_file=OUTPUT_PREFIX + ".model"
    )

    print("\nTokenizer training completed!")
    print("Actual vocabulary:", tokenizer.get_piece_size())

    print("\nSpecial token IDs:")
    print("PAD:", tokenizer.pad_id())
    print("UNK:", tokenizer.unk_id())
    print("BOS:", tokenizer.bos_id())
    print("EOS:", tokenizer.eos_id())

    # Test tokenizer
    sample = "Hello, how are you doing today?"

    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    print("\nTest sentence:", sample)
    print("Encoded IDs:", encoded)
    print("Decoded sentence:", decoded)

    # Evaluate unknown-token rate across datasets
    for name, filepath in [
        ("TRAIN", TRAIN_FILE),
        ("VALIDATION", VAL_FILE),
        ("TEST", TEST_FILE)
    ]:

        df = pd.read_csv(filepath)

        total_tokens = 0
        unknown_tokens = 0

        for sentence in df["sentence"].astype(str):

            pieces = tokenizer.encode(sentence)

            total_tokens += len(pieces)

            unknown_tokens += sum(
                token == tokenizer.unk_id()
                for token in pieces
            )

        unknown_rate = (
            unknown_tokens / total_tokens * 100
            if total_tokens else 0
        )

        print(f"\n{name} TOKENIZATION")
        print("Total tokens:", total_tokens)
        print("Unknown tokens:", unknown_tokens)
        print("Unknown rate:", round(unknown_rate, 4), "%")

    print("\nTokenizer files created:")
    print(OUTPUT_PREFIX + ".model")
    print(OUTPUT_PREFIX + ".vocab")

    print("\nSIGNSETU TOKENIZER READY!")


if __name__ == "__main__":
    main()
