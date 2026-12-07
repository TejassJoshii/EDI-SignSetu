import re
from collections import Counter

from signsetu_inference import load_model, generate_translation
import how2sign_data as data

NUM_EXAMPLES = 10


def normalize(sentence):
    return re.findall(r"[a-z0-9']+", sentence.lower())


def main():

    print("=" * 55)
    print("SIGNSETU MODEL EVALUATION")
    print("=" * 55)

    model = load_model()
    sequences, targets = data.load_split("test")

    total_matches = 0
    total_overlap = 0
    total_predicted = 0
    total_reference = 0
    predictions = []

    count = min(NUM_EXAMPLES, len(sequences))

    for i in range(count):

        prediction = generate_translation(model, sequences[i])

        reference = data.tokenizer.decode(
            targets[i][1:-1].tolist()
        )

        pred_words = normalize(prediction)
        ref_words = normalize(reference)

        pred_counts = Counter(pred_words)
        ref_counts = Counter(ref_words)

        overlap = sum((pred_counts & ref_counts).values())

        total_overlap += overlap
        total_predicted += len(pred_words)
        total_reference += len(ref_words)

        if pred_words == ref_words:
            total_matches += 1

        predictions.append(prediction)

        if i < 5:
            print("\nCLIP", i + 1)
            print("REFERENCE :", reference)
            print("PREDICTION:", prediction)

    precision = total_overlap / max(total_predicted, 1)
    recall = total_overlap / max(total_reference, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    print("\n" + "=" * 55)
    print("EVALUATION SUMMARY")
    print("=" * 55)

    print("Test clips evaluated:", count)
    print("Exact matches:", total_matches, "/", count)
    print("Exact match rate:", round(total_matches / max(count, 1) * 100, 2), "%")
    print("Word overlap precision:", round(precision * 100, 2), "%")
    print("Word overlap recall:", round(recall * 100, 2), "%")
    print("Word overlap F1:", round(f1 * 100, 2), "%")
    print("Unique predictions:", len(set(predictions)), "/", count)

    print("\nEvaluation completed.")
    print("Note: These are preliminary word-overlap metrics, not BLEU.")

if __name__ == "__main__":
    main()
