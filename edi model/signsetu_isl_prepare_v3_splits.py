import json
import re
import shutil
from pathlib import Path
import numpy as np

BASE = Path("isl_dataset_v3")
BACKUP = BASE / "backup_sentence_split"
SEED = 42

GLOSS_REPLACEMENTS = {
    "coffe": "coffee",
    "grandmother": "grand mother",
    "apet": "pet",
    "marraige": "marriage",
    "topings": "toppings",
    "seperate": "separate",
    "furnac": "furnace",
    "eyescolor": "eyes color",
    "congratulatiions": "congratulations",
    "donot": "do not",
    "dont": "do not",
}


def normalize_gloss_text(gloss: str) -> str:
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", str(gloss).lower())
    out = []
    for tok in tokens:
        rep = GLOSS_REPLACEMENTS.get(tok, tok)
        out.extend(rep.split())
    return " ".join(out)


def main():
    import pandas as pd
    BACKUP.mkdir(exist_ok=True)
    for name in ["train.csv", "validation.csv", "test.csv", "gloss_vocabulary.json"]:
        src = BASE / name
        dst = BACKUP / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    df = pd.read_csv(BASE / "metadata.csv")
    df["gloss_clean"] = df["gloss"].apply(normalize_gloss_text)

    rng = np.random.default_rng(SEED)

    train_rows = []
    val_rows = []
    test_rows = []

    paired_sids = []
    for sid, group in df.groupby("sentence_id", sort=True):
        if len(group) == 1:
            train_rows.append(group.iloc[0])
        elif len(group) == 2:
            paired_sids.append(sid)
        else:
            # Put all but last in train, keep at most 1 for eval if needed
            for i in range(len(group) - 1):
                train_rows.append(group.iloc[i])
            train_rows.append(group.iloc[-1])

    paired_sids = list(paired_sids)
    rng.shuffle(paired_sids)

    val_sids = set(paired_sids[:15])
    test_sids = set(paired_sids[15:30])

    for sid, group in df.groupby("sentence_id", sort=True):
        if len(group) != 2:
            continue
        rows = group.sample(frac=1.0, random_state=SEED + int(sid)).reset_index(drop=True)
        if sid in val_sids:
            train_rows.append(rows.iloc[0])
            val_rows.append(rows.iloc[1])
        elif sid in test_sids:
            train_rows.append(rows.iloc[0])
            test_rows.append(rows.iloc[1])
        else:
            train_rows.append(rows.iloc[0])
            train_rows.append(rows.iloc[1])

    def to_df(rows):
        out = pd.DataFrame(rows).sort_values("filename").reset_index(drop=True)
        out["gloss"] = out["gloss_clean"]
        return out.drop(columns=["gloss_clean"])

    train_df = to_df(train_rows)
    val_df = to_df(val_rows)
    test_df = to_df(test_rows)

    train_df.to_csv(BASE / "train.csv", index=False)
    val_df.to_csv(BASE / "validation.csv", index=False)
    test_df.to_csv(BASE / "test.csv", index=False)

    # Build vocabulary from training split
    vocab_tokens = sorted(
        {
            tok
            for g in train_df["gloss"]
            for tok in str(g).split()
        }
    )
    token_to_id = {"<PAD>": 0, "<UNK>": 1}
    for idx, tok in enumerate(vocab_tokens, start=2):
        token_to_id[tok] = idx
    id_to_token = {str(v): k for k, v in token_to_id.items()}

    with open(BASE / "gloss_vocabulary.json", "w") as f:
        json.dump(
            {"token_to_id": token_to_id, "id_to_token": id_to_token},
            f,
            indent=2,
        )

    # Verify zero overlap & zero OOV
    tr_files = set(train_df["filename"])
    va_files = set(val_df["filename"])
    te_files = set(test_df["filename"])
    assert not (tr_files & va_files)
    assert not (tr_files & te_files)
    assert not (va_files & te_files)

    for split_name, sdf in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        oov = [
            tok
            for g in sdf["gloss"]
            for tok in str(g).split()
            if tok not in token_to_id
        ]
        print(f"{split_name}: {len(sdf)} clips | OOV tokens: {len(oov)}")

    print("Vocabulary size (including <PAD> and <UNK>):", len(token_to_id))


if __name__ == "__main__":
    main()
