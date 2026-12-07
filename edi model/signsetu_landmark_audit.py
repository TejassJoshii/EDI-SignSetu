import os
import numpy as np
import pandas as pd

BASE = "how2sign_dataset_8k"
SEQ_DIR = os.path.join(BASE, "sequences")

GROUPS = {
    "Body": (0, 25),
    "Face": (25, 95),
    "Left hand": (95, 116),
    "Right hand": (116, 137),
}

metadata = pd.read_csv(os.path.join(BASE, "metadata.csv"))

confidence_sums = {name: 0.0 for name in GROUPS}
point_counts = {name: 0 for name in GROUPS}
frame_counts = {name: 0 for name in GROUPS}
valid_counts = {name: 0 for name in GROUPS}

print("SIGNSETU LANDMARK QUALITY AUDIT")
print("Sequences:", len(metadata))

for _, row in metadata.iterrows():
    path = os.path.join(SEQ_DIR, row["filename"])
    sequence = np.load(path).reshape(-1, 137, 3)

    for name, (start, end) in GROUPS.items():
        confidence = sequence[:, start:end, 2]

        confidence_sums[name] += float(confidence.sum())
        point_counts[name] += confidence.size
        frame_counts[name] += len(confidence)
        valid_counts[name] += int((confidence > 0.5).sum())

print("\nLANDMARK CONFIDENCE RESULTS")
print("-" * 55)

for name in GROUPS:
    total = point_counts[name]
    detected = valid_counts[name]

    print(f"\n{name}")
    print("Average confidence:",
          round(confidence_sums[name] / max(total, 1), 4))
    print("Points above 0.5:",
          f"{detected / max(total, 1) * 100:.2f}%")
    print("Total points:", total)

print("\nAUDIT COMPLETED")
