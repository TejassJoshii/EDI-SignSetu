import os
import numpy as np
import pandas as pd

BASE = "how2sign_dataset_8k"
metadata = pd.read_csv(f"{BASE}/metadata.csv")

left_good = []
right_good = []
both_good = []
left_missing = []
right_missing = []

for _, row in metadata.iterrows():
    path = os.path.join(BASE, "sequences", row["filename"])
    x = np.load(path).reshape(-1, 137, 3)

    left = x[:, 95:116, 2]
    right = x[:, 116:137, 2]

    left_detected = (left > 0.5).sum(axis=1)
    right_detected = (right > 0.5).sum(axis=1)

    left_good.append(np.mean(left_detected >= 10) * 100)
    right_good.append(np.mean(right_detected >= 10) * 100)
    both_good.append(np.mean(
        (left_detected >= 10) & (right_detected >= 10)
    ) * 100)

    left_missing.append(np.mean((left == 0).all(axis=1)) * 100)
    right_missing.append(np.mean((right == 0).all(axis=1)) * 100)

print("=" * 55)
print("SIGNSETU HAND VISIBILITY AUDIT")
print("=" * 55)

for name, values in [
    ("Left hand: frames with >=10 detected points", left_good),
    ("Right hand: frames with >=10 detected points", right_good),
    ("Both hands: frames with >=10 points each", both_good),
    ("Left hand: completely missing frames", left_missing),
    ("Right hand: completely missing frames", right_missing),
]:
    print(f"\n{name}")
    print("Average:", round(float(np.mean(values)), 2), "%")
    print("Median:", round(float(np.median(values)), 2), "%")
    print("Worst 10% boundary:", round(float(np.percentile(values, 10)), 2), "%")

print("\nAUDIT COMPLETED")
