import numpy as np
import how2sign_data as data
from signsetu_compare_8k import load_model, generate_translation

CHECKPOINTS = {
    "Original 2K": "signsetu_checkpoints/signsetu_best.weights.h5",
    "8K Pilot": "signsetu_checkpoints/signsetu_8k_pilot_after_100.weights.h5",
}

def main():
    sequences, targets = data.load_split("validation")

    print("\nSIGNSETU VISUAL INPUT DIAGNOSTIC")

    for name, path in CHECKPOINTS.items():
        print(f"\nLoading {name}...")
        model = load_model(path)

        for i in range(3):
            sequence = sequences[i]

            zero_input = np.zeros_like(sequence)
            reversed_input = sequence[::-1].copy()

            print("\n" + "=" * 55)
            print(f"{name} | CLIP {i + 1}")

            print("\nREFERENCE:")
            print(data.tokenizer.decode(targets[i][1:-1].tolist()))

            print("\nORIGINAL INPUT:")
            print(generate_translation(model, sequence))

            print("\nZEROED INPUT:")
            print(generate_translation(model, zero_input))

            print("\nREVERSED INPUT:")
            print(generate_translation(model, reversed_input))

if __name__ == "__main__":
    main()
