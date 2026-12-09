import argparse
import csv
import math
import numpy as np

LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")


def substitution_costs(cm, alpha=1.0):
    """cost[true][observed] = how surprising it is to see `observed` when `true` was signed,
    relative to seeing the correct letter (0 for a correct letter, larger for rare mistakes)."""
    cm = np.asarray(cm, dtype=float) + alpha
    p = cm / cm.sum(axis=1, keepdims=True)
    cost = {}
    for i, t in enumerate(LETTERS):
        cost[t] = {}
        for j, o in enumerate(LETTERS):
            cost[t][o] = 0.0 if i == j else max(0.0, math.log(p[i, i] / p[i, j]))
    return cost


def load_words(path, min_len=2, max_len=12):
    words = []
    for line in open(path):
        w = line.strip().upper()
        if w.isalpha() and min_len <= len(w) <= max_len and "J" not in w and "Z" not in w:
            words.append(w)
    return words


def word_cost(word, obs, cost, gap, best):
    """Weighted edit distance between a dictionary word and the observed letters.
    Gives up early once it cannot beat `best`."""
    prev = [j * gap for j in range(len(obs) + 1)]
    for i, t in enumerate(word, 1):
        row = cost[t]
        cur = [i * gap]
        for j, o in enumerate(obs, 1):
            cur.append(min(prev[j - 1] + row[o], prev[j] + gap, cur[j - 1] + gap))
        if min(cur) >= best:
            return best
        prev = cur
    return prev[-1]


def correct(obs, words, cost, gap=4.0, threshold=6.0):
    """Return the closest dictionary word, or the raw letters if nothing is close enough."""
    if not obs:
        return obs
    best, best_word = threshold, obs  # keep the raw string unless something beats the threshold
    for w in words:
        if abs(len(w) - len(obs)) > 2:
            continue
        c = word_cost(w, obs, cost, gap, best)
        if c < best:
            best, best_word = c, w
    return best_word


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j - 1] + (x != y), prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    return prev[-1]


if __name__ == "__main__":
    # usage: python src\decoder.py --csv results\word_test_p2.csv --cm results\cnn_confusion_TAG.npy
    #                              --words word_lists\words_alpha.txt
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--cm", required=True)
    parser.add_argument("--words", required=True)
    parser.add_argument("--gap", type=float, default=4.0)
    parser.add_argument("--thr", type=float, default=6.0)
    args = parser.parse_args()

    cost = substitution_costs(np.load(args.cm))
    vocab = load_words(args.words)
    print(f"{len(vocab)} dictionary words loaded")

    rows = list(csv.DictReader(open(args.csv)))
    n = len(rows)
    raw_ok = cor_ok = raw_err = cor_err = chars = 0
    out = []
    for r in rows:
        target = r["target"].strip().upper()
        raw = r["raw"].strip().upper()
        fixed = correct(raw, vocab, cost, args.gap, args.thr)
        raw_ok += raw == target
        cor_ok += fixed == target
        raw_err += edit_distance(raw, target)
        cor_err += edit_distance(fixed, target)
        chars += len(target)
        out.append([target, raw, fixed])
        print(f"{target:12s} raw: {raw:12s} corrected: {fixed}")

    print(f"\nwords: {n}")
    print(f"raw        word accuracy {raw_ok / n:.3f}   character error rate {raw_err / chars:.3f}")
    print(f"corrected  word accuracy {cor_ok / n:.3f}   character error rate {cor_err / chars:.3f}")
    with open(args.csv.replace(".csv", "_eval.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "raw", "corrected"])
        w.writerows(out)
