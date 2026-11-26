"""Evaluate fastText models: rare-word similarity, analogies, and neighbour frequency.

Usage (from thesis/fastText):
  python evaluate.py ../models/sg_word.bin ../models/sg_3_6.bin \
      --rw ../data/rw/rw.txt --card ../data/card660.tsv \
      --analogy ../data/questions-words.txt

  # all models at once:
  python evaluate.py ../models/*.bin --rw ... --card ... --analogy ...

Every dataset flag is optional; leave out the ones you don't have yet.
Results are appended to ../results/results.csv in long format:
  model, task, subset, value, n
so later runs simply add rows and you can plot/pivot with pandas.

What is measured
- Similarity (RW, Card-660): Spearman rho between human scores and cosine.
  Subsets: all pairs, in-vocabulary pairs, and frequency bins of the RARER
  word of each pair (OOV = not in the model vocabulary, i.e. < minCount).
  OOV words get their vector from subwords; a model without subwords gives
  them a zero vector (cosine 0), which is the honest "no information" score.
- Analogies (Google set): 3CosAdd accuracy over the 30k most frequent words,
  semantic and syntactic sections separately. Questions with a word outside
  the top 30k are skipped (coverage is reported).
- Neighbour frequency: for frequent query words, how rare are their 10 nearest
  neighbours? (median neighbour count, share of neighbours seen < 100 times).
  Tests the "rare words crowd the neighbourhood" effect seen with 'king'.
"""
import argparse
import csv
import os
import time
import warnings

import fasttext
import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")  # spearmanr warns on constant input (e.g. all-zero OOV)

BINS = [  # (lower, upper inclusive, label); frequency of the rarer word in the pair
    (5, 49, "freq 5-49"),
    (50, 499, "freq 50-499"),
    (500, 4999, "freq 500-4999"),
    (5000, float("inf"), "freq 5000+"),
]


def bin_label(f):
    if f == 0:
        return "OOV"
    for lo, hi, name in BINS:
        if lo <= f <= hi:
            return name
    return "OOV"  # below minCount


# ---------- helpers ----------

def unit(m):
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def term_tokens(term):
    return term.replace("_", " ").split()


def term_vec(model, term):
    toks = term_tokens(term)
    return np.mean([model.get_word_vector(t) for t in toks], axis=0)


def term_freq(counts, term):
    return min(counts.get(t, 0) for t in term_tokens(term))


def load_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            try:
                score = float(parts[2])
            except ValueError:  # header line
                continue
            pairs.append((parts[0].strip().lower(), parts[1].strip().lower(), score))
    return pairs


def rho(gold, pred, mask):
    if mask.sum() < 10:
        return float("nan")
    return float(spearmanr(gold[mask], pred[mask]).correlation)


# ---------- tasks ----------

def eval_similarity(model, counts, pairs, task):
    gold, pred, freqs, zero = [], [], [], 0
    for w1, w2, s in pairs:
        v1, v2 = term_vec(model, w1), term_vec(model, w2)
        d = np.linalg.norm(v1) * np.linalg.norm(v2)
        zero += d == 0
        pred.append(float(v1 @ v2 / d) if d > 0 else 0.0)
        gold.append(s)
        freqs.append(min(term_freq(counts, w1), term_freq(counts, w2)))
    gold, pred, freqs = np.array(gold), np.array(pred), np.array(freqs)
    labels = np.array([bin_label(f) for f in freqs])

    rows = [(task, "all", rho(gold, pred, np.ones_like(gold, bool)), len(gold))]
    inv = freqs > 0
    rows.append((task, "in-vocab", rho(gold, pred, inv), int(inv.sum())))
    for name in ["OOV"] + [b[2] for b in BINS]:
        m = labels == name
        rows.append((task, name, rho(gold, pred, m), int(m.sum())))
    rows.append((task, "share pairs with zero vector", zero / len(gold), len(gold)))
    return rows


def eval_analogy(M, words, path, topn=30000):
    idx = {w: i for i, w in enumerate(words[:topn])}
    Mt = M[:topn]
    sections, cur = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith(":"):
                cur = line[1:].strip()
                sections[cur] = []
                continue
            q = line.lower().split()
            if len(q) == 4 and cur is not None:
                sections[cur].append(q)

    stats = {"semantic": [0, 0, 0], "syntactic": [0, 0, 0]}  # correct, answered, total
    for name, qs in sections.items():
        kind = "syntactic" if name.startswith("gram") else "semantic"
        stats[kind][2] += len(qs)
        ok = [[idx[w] for w in q] for q in qs if all(w in idx for w in q)]
        if not ok:
            continue
        ok = np.array(ok)
        for s in range(0, len(ok), 1000):
            a, b, c, d = ok[s:s + 1000].T
            target = unit(Mt[b] - Mt[a] + Mt[c])
            scores = target @ Mt.T
            r = np.arange(len(a))
            scores[r, a] = scores[r, b] = scores[r, c] = -np.inf
            stats[kind][0] += int((scores.argmax(1) == d).sum())
            stats[kind][1] += len(a)

    rows = []
    for kind, (corr, ans, tot) in stats.items():
        rows.append(("analogy", kind, corr / ans if ans else float("nan"), ans))
    corr = sum(s[0] for s in stats.values())
    ans = sum(s[1] for s in stats.values())
    tot = sum(s[2] for s in stats.values())
    rows.append(("analogy", "total", corr / ans if ans else float("nan"), ans))
    rows.append(("analogy", "coverage", ans / tot if tot else float("nan"), tot))
    return rows


def eval_neighbours(M, words, freqs, nq=300, k=10, lo=1000, hi=5000):
    hi = min(hi, len(words) - 1)
    lo = min(lo, hi)
    q_ids = np.unique(np.linspace(lo, hi, nq).astype(int))
    nbr_counts = []
    for s in range(0, len(q_ids), 50):
        ids = q_ids[s:s + 50]
        sims = M[ids] @ M.T
        sims[np.arange(len(ids)), ids] = -np.inf  # exclude the query itself
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        nbr_counts.append(freqs[top].ravel())
    nbr = np.concatenate(nbr_counts)
    return [
        ("neighbours", "median neighbour freq", float(np.median(nbr)), len(q_ids)),
        ("neighbours", "share neighbours freq<100", float((nbr < 100).mean()), len(q_ids)),
    ]


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help=".bin model files")
    ap.add_argument("--rw", help="Stanford Rare Words file (rw.txt)")
    ap.add_argument("--card", help="Card-660 file (tab-separated: word1 word2 score)")
    ap.add_argument("--analogy", help="Google analogy file (questions-words.txt)")
    ap.add_argument("--out", default="../results/results.csv")
    args = ap.parse_args()

    datasets = {}
    if args.rw:
        datasets["RW"] = load_pairs(args.rw)
    if args.card:
        datasets["Card-660"] = load_pairs(args.card)
    for name, pairs in datasets.items():
        print(f"{name}: {len(pairs)} pairs")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    done = set()
    if not new_file:  # skip models already evaluated, so reruns don't duplicate rows
        with open(args.out) as fh:
            done = {row["model"] for row in csv.DictReader(fh)}
    with open(args.out, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["model", "task", "subset", "value", "n"])

        for path in args.models:
            name = os.path.splitext(os.path.basename(path))[0]
            if name in done:
                print(f"skip {name} (already in {args.out})")
                continue
            t0 = time.time()
            model = fasttext.load_model(path)
            words, counts_arr = model.get_words(include_freq=True)
            counts = dict(zip(words, counts_arr))
            freqs = np.asarray(counts_arr)
            M = unit(np.stack([model.get_word_vector(w) for w in words]).astype(np.float32))

            rows = []
            for task, pairs in datasets.items():
                rows += eval_similarity(model, counts, pairs, task)
            if args.analogy:
                rows += eval_analogy(M, words, args.analogy)
            rows += eval_neighbours(M, words, freqs)

            print(f"\n=== {name}  ({time.time() - t0:.0f}s)")
            for task, subset, value, n in rows:
                print(f"  {task:<11}{subset:<28}{value:8.3f}   n={n}")
                writer.writerow([name, task, subset, f"{value:.4f}", n])
            fh.flush()
            del model, M

    print(f"\nresults appended to {args.out}")


if __name__ == "__main__":
    main()
