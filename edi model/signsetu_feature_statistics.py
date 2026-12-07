import os
import numpy as np
import pandas as pd

BASE = "how2sign_dataset_8k"
metadata = pd.read_csv(f"{BASE}/metadata.csv")

GROUPS = {
    "Body": (0, 25),
    "Face": (25, 95),
    "Left hand": (95, 116),
    "Right hand": (116, 137),
}

values = {name: [] for name in GROUPS}

print("Analyzing", len(metadata), "sequences...")

for _, row in metadata.iterrows():
    path = os.path.join(BASE, "sequences", row["filename"])
    sequence = np.load(path).reshape(-1, 137, 3)

    for name, (start, end) in GROUPS.items():
        group = sequence[:, start:end, :]
        values[name].append(group.reshape(-1, 3))

print("\nFEATURE STATISTICS")
print("-" * 60)

for name, arrays in values.items():
    data = np.concatenate(arrays, axis=0)

    xy = data[:, :2]
    confidence = data[:, 2]

    print(f"\n{name}")
    print("Coordinate mean:", round(float(xy.mean()), 5))
    print("Coordinate std:", round(float(xy.std()), 5))
    print("Coordinate mean absolute value:",
          round(float(np.abs(xy).mean()), 5))
    print("Confidence mean:", round(float(confidence.mean()), 5))
    print("Confidence std:", round(float(confidence.std()), 5))

print("\nSTATISTICS COMPLETED")
