"""Build BPE and Morfessor segmentation files for the patched fastText (-segFile).

Usage (from thesis/fastText):
  python segment.py --vocab-model ../models/sg_word.bin \
      --rw ../data/rw/rw.txt --card ../data/card-660/dataset.tsv \
      --analogy ../data/questions-words.txt \
      --bpe 1000 8000 32000 --morfessor --out ../segs

Output: one file per segmentation, e.g. ../segs/bpe_8000.txt, ../segs/morf.txt
with lines   word<TAB>piece piece piece
covering the full training vocabulary PLUS every word in the evaluation sets
(so OOV test words get pieces too).

- Vocabulary + counts are taken from an existing fastText model, so they match
  the training vocabulary exactly (same corpus, same -minCount).
- BPE: original Sennrich et al. (2016) implementation (subword-nmt), learned on
  the word-frequency list. The number = number of merge operations.
- Morfessor: Morfessor 2.0 Baseline (Virpioja et al. 2013), trained on word
  types (each word counted once, the usual setting for morphological
  segmentation). Every word, seen or unseen, is segmented with Viterbi so
  vocabulary and test words are treated the same way.
"""
import argparse
import os
import random
import tempfile
import time

import fasttext

EXAMPLES = ["unfriendliness", "walked", "ornithologist", "kingship",
            "compuuter", "undatable", "circumvents", "biocomputer"]


def test_words(args):
    words = set()
    for path in [args.rw, args.card]:
        if not path:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    parts = line.split()
                for term in parts[:2]:
                    words.update(term.strip().lower().replace("_", " ").split())
    if args.analogy:
        with open(args.analogy, encoding="utf-8") as f:
            for line in f:
                if not line.startswith(":"):
                    words.update(line.lower().split())
    return words


def write_seg(path, segs, vocab):
    with open(path, "w", encoding="utf-8") as f:
        for w, pieces in segs.items():
            f.write(w + "\t" + " ".join(pieces) + "\n")
    n_pieces = [len(p) for p in segs.values()]
    print(f"  wrote {path}: {len(segs):,} words, "
          f"{sum(n_pieces) / len(n_pieces):.2f} pieces/word on average, "
          f"{len({x for p in segs.values() for x in p}):,} distinct pieces")
    in_v = [w for w in segs if w in vocab]
    extra = [w for w in segs if w not in vocab]
    unsplit_v = sum(len(segs[w]) == 1 for w in in_v) / max(len(in_v), 1)
    unsplit_x = sum(len(segs[w]) == 1 for w in extra) / max(len(extra), 1)
    print(f"  unsplit: {unsplit_v:.1%} of vocabulary words, "
          f"{unsplit_x:.1%} of the {len(extra):,} extra (OOV) evaluation words")
    for w in EXAMPLES:
        if w in segs:
            print(f"    {w:<16} -> {' + '.join(segs[w])}")


def run_bpe(vocab, all_words, merges, out_dir):
    from subword_nmt.apply_bpe import BPE
    from subword_nmt.learn_bpe import learn_bpe

    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt", encoding="utf-8") as d:
        for w, c in vocab.items():
            d.write(f"{w} {c}\n")
        dict_path = d.name
    codes_path = os.path.join(out_dir, f"bpe_{merges}.codes")
    with open(dict_path, encoding="utf-8") as fin, open(codes_path, "w", encoding="utf-8") as fout:
        learn_bpe(fin, fout, merges, min_frequency=2, is_dict=True)
    os.unlink(dict_path)

    with open(codes_path, encoding="utf-8") as codes:
        bpe = BPE(codes, separator="@@")
    segs = {}
    for w in all_words:
        pieces = bpe.segment_tokens([w])
        segs[w] = [p[:-2] if p.endswith("@@") else p for p in pieces]
    print(f"BPE {merges} merges ({time.time() - t0:.0f}s)")
    write_seg(os.path.join(out_dir, f"bpe_{merges}.txt"), segs, vocab)


def run_morfessor(vocab, all_words, alpha, out_dir, max_train):
    import morfessor

    t0 = time.time()
    train_words = list(vocab)
    if max_train and len(train_words) > max_train:
        # most frequent words first: these are the most reliable to learn from
        train_words = sorted(train_words, key=vocab.get, reverse=True)[:max_train]
    model = morfessor.BaselineModel(corpusweight=alpha)
    model.load_data([(1, w) for w in train_words])  # type-based training
    model.train_batch()
    segs = {w: model.viterbi_segment(w)[0] for w in all_words}
    name = "morf" if alpha == 1.0 else f"morf_a{alpha:g}"
    print(f"Morfessor alpha={alpha:g}, trained on {len(train_words):,} word types "
          f"({time.time() - t0:.0f}s)")
    write_seg(os.path.join(out_dir, f"{name}.txt"), segs, vocab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-model", required=True, help="any .bin trained on the same corpus")
    ap.add_argument("--rw")
    ap.add_argument("--card")
    ap.add_argument("--analogy")
    ap.add_argument("--bpe", type=int, nargs="*", default=[], help="numbers of BPE merges")
    ap.add_argument("--morfessor", action="store_true")
    ap.add_argument("--morf-alpha", type=float, nargs="*", default=[1.0],
                    help="Morfessor corpus weight(s); higher = fewer splits")
    ap.add_argument("--morf-max-train", type=int, default=0,
                    help="train Morfessor on only the N most frequent words (0 = all)")
    ap.add_argument("--out", default="../segs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = fasttext.load_model(args.vocab_model)
    words, counts = model.get_words(include_freq=True)
    vocab = {w: int(c) for w, c in zip(words, counts) if w != "</s>"}
    del model
    extra = test_words(args) - set(vocab)
    all_words = list(vocab) + sorted(extra)
    print(f"vocabulary: {len(vocab):,} words; extra evaluation words: {len(extra):,}")

    for merges in args.bpe:
        run_bpe(vocab, all_words, merges, args.out)
    if args.morfessor:
        for alpha in args.morf_alpha:
            run_morfessor(vocab, all_words, alpha, args.out, args.morf_max_train)


if __name__ == "__main__":
    main()
