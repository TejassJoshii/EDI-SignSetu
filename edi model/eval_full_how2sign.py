import re
from collections import Counter
from signsetu_inference import load_model, generate_translation
import how2sign_data as data

def normalize(sentence):
    return re.findall(r"[a-z0-9']+", sentence.lower())

def sentence_bleu1_and_2(ref_tokens, pred_tokens):
    if not pred_tokens:
        return 0.0, 0.0
    # BLEU-1
    ref_1 = Counter(ref_tokens)
    pred_1 = Counter(pred_tokens)
    p1 = sum((ref_1 & pred_1).values()) / len(pred_tokens)
    # BLEU-2
    ref_2 = Counter(zip(ref_tokens, ref_tokens[1:]))
    pred_2 = Counter(zip(pred_tokens, pred_tokens[1:]))
    p2 = sum((ref_2 & pred_2).values()) / max(len(pred_tokens) - 1, 1) if len(pred_tokens) > 1 else 0.0
    # Brevity penalty
    bp = 1.0 if len(pred_tokens) >= len(ref_tokens) else pow(2.718281828, 1.0 - len(ref_tokens) / len(pred_tokens))
    bleu1 = bp * p1
    bleu2 = bp * ((p1 * p2) ** 0.5) if p1 > 0 and p2 > 0 else 0.0
    return bleu1, bleu2

def rouge_l_f1(ref_tokens, pred_tokens):
    if not ref_tokens or not pred_tokens:
        return 0.0
    m, n = len(ref_tokens), len(pred_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            dp[i+1][j+1] = dp[i][j] + 1 if ref_tokens[i] == pred_tokens[j] else max(dp[i][j+1], dp[i+1][j])
    lcs = dp[m][n]
    prec, rec = lcs / n, lcs / m
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

model = load_model()
sequences, targets = data.load_split("test")
total = len(sequences)

exact, overlap_sum, pred_len_sum, ref_len_sum = 0, 0, 0, 0
bleu1_sum, bleu2_sum, rouge_sum = 0.0, 0.0, 0.0
predictions = []

print(f"Evaluating all {total} test clips...")
for i in range(total):
    pred = generate_translation(model, sequences[i])
    ref = data.tokenizer.decode(targets[i][1:-1].tolist())
    pw, rw = normalize(pred), normalize(ref)

    overlap = sum((Counter(pw) & Counter(rw)).values())
    overlap_sum += overlap
    pred_len_sum += len(pw)
    ref_len_sum += len(rw)
    if pw == rw:
        exact += 1

    b1, b2 = sentence_bleu1_and_2(rw, pw)
    bleu1_sum += b1
    bleu2_sum += b2
    rouge_sum += rouge_l_f1(rw, pw)
    predictions.append(pred)

    if (i + 1) % 50 == 0 or (i + 1) == total:
        print(f"  Processed {i+1}/{total}")

prec = overlap_sum / max(pred_len_sum, 1)
rec = overlap_sum / max(ref_len_sum, 1)
f1 = 2 * prec * rec / max(prec + rec, 1e-12)

report = f"""=======================================================
HOW2SIGN FULL TEST EVALUATION ({total} CLIPS)
=======================================================
Exact Sentence Matches : {exact} / {total} ({exact/total*100:.2f}%)
Unique Predictions     : {len(set(predictions))} / {total} ({len(set(predictions))/total*100:.2f}%)
Word Overlap Precision : {prec*100:.2f}%
Word Overlap Recall    : {rec*100:.2f}%
Word Overlap F1        : {f1*100:.2f}%
Corpus Mean BLEU-1     : {bleu1_sum/total*100:.2f}
Corpus Mean BLEU-2     : {bleu2_sum/total*100:.2f}
Corpus Mean ROUGE-L F1 : {rouge_sum/total*100:.2f}%
=======================================================
Top 5 Most Frequent Predictions:
"""
for sent, cnt in Counter(predictions).most_common(5):
    report += f"  [{cnt}x] {sent}\n"

print("\n" + report)
with open("how2sign_eval_results.txt", "w") as f:
    f.write(report)
