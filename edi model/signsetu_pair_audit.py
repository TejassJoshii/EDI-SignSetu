import os
import pandas as pd
import numpy as np

BASE = "how2sign_dataset_8k"
ANNOTATIONS = "how2sign_realigned_train.csv"

metadata = pd.read_csv(f"{BASE}/metadata.csv")
annotations = pd.read_csv(ANNOTATIONS, sep="\t")

print("=" * 60)
print("SIGNSETU VISUAL-LABEL PAIR AUDIT")
print("=" * 60)

print("\n1. DATASET COUNTS")
print("Metadata rows:", len(metadata))
print("Annotation rows:", len(annotations))
print("Unique dataset clips:", metadata["clip_name"].nunique())

print("\n2. DUPLICATE CHECKS")
print("Duplicate clip names:", metadata["clip_name"].duplicated().sum())
print("Duplicate filenames:", metadata["filename"].duplicated().sum())

print("\n3. ANNOTATION MATCHING")

annotation_lookup = annotations.drop_duplicates(
    "SENTENCE_NAME"
).set_index("SENTENCE_NAME")

matched = 0
sentence_matches = 0
missing = 0

for _, row in metadata.iterrows():
    clip = row["clip_name"]

    if clip not in annotation_lookup.index:
        missing += 1
        continue

    matched += 1
    original_sentence = str(
        annotation_lookup.loc[clip, "SENTENCE"]
    ).strip()

    dataset_sentence = str(row["sentence"]).strip()

    if original_sentence == dataset_sentence:
        sentence_matches += 1

print("Clips found in annotations:", matched)
print("Missing annotation clips:", missing)
print("Exact sentence matches:", sentence_matches)
print("Sentence mismatches:", matched - sentence_matches)

print("\n4. RANDOM EXAMPLES")

sample = metadata.sample(
    n=min(5, len(metadata)),
    random_state=42
)

for _, row in sample.iterrows():
    print("\nClip:", row["clip_name"])
    print("Dataset sentence:", row["sentence"])

    if row["clip_name"] in annotation_lookup.index:
        print(
            "Annotation sentence:",
            annotation_lookup.loc[row["clip_name"], "SENTENCE"]
        )

    path = os.path.join(BASE, "sequences", row["filename"])

    if os.path.isfile(path):
        sequence = np.load(path)
        print("Sequence shape:", sequence.shape)
        print("Finite values:", np.isfinite(sequence).all())
        print("Feature standard deviation:", round(float(sequence.std()), 5))
    else:
        print("SEQUENCE FILE MISSING")

print("\nAUDIT COMPLETED")
