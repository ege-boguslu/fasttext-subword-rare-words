"""Build a balanced English Wikipedia training corpus (random articles).

Why: fil9 / enwik9 is the FIRST 1 GB of the 2006 dump, i.e. the oldest pages in
page-ID order, not a random sample. This script draws articles uniformly at
random from a full recent dump (wikimedia/wikipedia on Hugging Face, plain text)
and cleans them exactly like wikifil.pl cleaned fil9, so only the sampling
changes.

Usage (from thesis/fastText):
  pip install huggingface_hub pyarrow
  python prepare_wiki.py --out ../data/wiki_bal.txt

Defaults: snapshot 20231101.en, 124,301,826 words (= size of fil9), seed 0.
Files are downloaded one at a time and deleted after use, so only ~1 file
(a few hundred MB) is on disk at any moment. One article per output line.
"""
import argparse
import os
import random
import re
import time

DIGITS = {str(d): f" {w} " for d, w in enumerate(
    "zero one two three four five six seven eight nine".split())}
DIGIT_RE = re.compile(r"[0-9]")
NONLETTER_RE = re.compile(r"[^a-z]+")


def clean(text):
    """Same output alphabet as wikifil.pl: lowercase a-z and single spaces,
    digits spelled out, every other character becomes a space."""
    text = text.lower()
    text = DIGIT_RE.sub(lambda m: DIGITS[m.group()], text)
    return NONLETTER_RE.sub(" ", text).strip()


def list_files(snapshot):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files("wikimedia/wikipedia", repo_type="dataset")
    return sorted(f for f in files if f.startswith(snapshot + "/") and f.endswith(".parquet"))


def iter_articles(path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=["title", "text"], batch_size=2000):
        cols = batch.to_pydict()
        yield from zip(cols["title"], cols["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="20231101.en")
    ap.add_argument("--words", type=int, default=124_301_826, help="target size (fil9 = 124,301,826)")
    ap.add_argument("--rate", type=float, default=0.05,
                    help="share of articles drawn before cutting to --words (must give > --words)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="../data/wiki_bal.txt")
    ap.add_argument("--workdir", default="../data/_wiki_download")
    ap.add_argument("--local-files", nargs="*", help="(testing) use these parquet files instead of downloading")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    t0 = time.time()
    files = args.local_files or list_files(args.snapshot)
    print(f"{len(files)} files in {args.snapshot if not args.local_files else 'local test set'}")

    picked, seen = [], 0
    for i, f in enumerate(files, 1):
        if args.local_files:
            path = f
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download("wikimedia/wikipedia", f, repo_type="dataset", local_dir=args.workdir)
        n_before = len(picked)
        for title, text in iter_articles(path):
            seen += 1
            if rng.random() < args.rate:
                txt = clean(text)
                if txt:
                    picked.append((title, txt))
        if not args.local_files:
            os.remove(path)  # keep disk use bounded
        print(f"  [{i}/{len(files)}] {os.path.basename(f)}: +{len(picked) - n_before:,} articles "
              f"(total sampled {len(picked):,} of {seen:,} seen, {time.time() - t0:.0f}s)", flush=True)

    rng.shuffle(picked)  # random order, so no topic/ID ordering survives in the file
    written = n_articles = 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out, \
         open(os.path.splitext(args.out)[0] + ".titles.txt", "w", encoding="utf-8") as titles:
        for title, txt in picked:
            words = txt.split(" ")
            if written + len(words) > args.words:
                words = words[: args.words - written]  # cut the last article to hit the target exactly
            out.write(" ".join(words) + "\n")
            titles.write(title + "\n")
            written += len(words)
            n_articles += 1
            if written >= args.words:
                break

    print(f"\nwrote {args.out}: {written:,} words from {n_articles:,} random articles "
          f"({time.time() - t0:.0f}s); article titles in {os.path.splitext(args.out)[0]}.titles.txt")
    if written < args.words:
        print(f"!!! only {written:,} words; rerun with a higher --rate (e.g. {args.rate * 1.5:.3f})")


if __name__ == "__main__":
    main()
