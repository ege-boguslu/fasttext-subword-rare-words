# Choosing Subword Units for Rare Words: Character N-grams, BPE and Morfessor in fastText

Code for my BSc thesis (Cognitive Science and Artificial Intelligence, Tilburg University, 2026).

The thesis studies how the choice of subword units affects fastText's representations of rare and unseen words. fastText was extended so that it can use any external segmentation (BPE, Morfessor) instead of, or in addition to, its built-in character n-grams. 19 configurations × 3 seeds (57 skip-gram models) were trained on a balanced random sample of English Wikipedia and evaluated on rare-word similarity (Stanford Rare Word, Card-660) and word analogies.

## Repository structure

```
patches/
  segmentation_v2.patch    fastText change: -segFile / -segMode / -segMarkers (BPE, Morfessor units)
  fix_uniform_init.patch   fix for a fastText initialisation bug with fewer than 10 threads
scripts/
  prepare_wiki.py          builds the balanced corpus (random Wikipedia articles, cleaned like fil9)
  segment.py               learns BPE (subword-nmt) and Morfessor segmentations of the vocabulary
  run_grid.sh              trains all 19 configurations for the given seeds and evaluates them
  evaluate.py              RW / Card-660 Spearman (overall, OOV, by frequency), analogies, neighbour diagnostic
analysis/
  analyse.py               raw results -> mean/std over seeds, figures and LaTeX tables of the thesis
results/
  results_bal.csv          raw evaluation output of all 57 models
  summary_bal.csv          mean and standard deviation over the 3 seeds
figures/                   figures (and table rows) as used in the thesis
```

## What the fastText patch does

`segmentation_v2.patch` (about 170 lines of C++ in `src/args.*`, `src/dictionary.*`, `src/fasttext.cc`) adds three options:

| Option | Meaning |
|---|---|
| `-segFile FILE` | table with one line per word: `word<TAB>piece piece ...` |
| `-segMode replace\|add` | use only these pieces (`replace`) or pieces plus the usual char n-grams (`add`) |
| `-segMarkers 1\|0` | mark the first/last piece with `<` and `>` (default 1) |

Pieces are hashed into the same bucket space as character n-grams (with a `#SEG#` prefix, so they never share a row with a char n-gram of the same spelling). Every vocabulary word keeps its own word row, as in standard fastText. Design decisions, explained in Section III-B of the thesis:

- **Unsplit words get no piece**, because a single piece identical to the word would only duplicate its own row.
- **Pieces never used by a vocabulary word are skipped** for unseen words, because their rows were never trained. Such words get no vector, like in the word-only baseline.
- **The segmentation table is stored inside the `.bin` model** (model file version 14), so models are self-contained. Older models (version 12) still load.

`fix_uniform_init.patch`: fastText fills the input matrix with random values in ten fixed blocks, but only starts as many workers as there are threads, so with `-thread` below 10 part of the matrix stays uninitialised. The patch always fills all ten blocks. With 10 or more threads, which all models in the thesis used, it produces exactly the same matrix.

## Reproducing the experiments

Tested on macOS (Apple M3 Max, 48 GB RAM) with Python 3.11. Expect about 10 hours of training for 57 models and about 55 GB of disk space.

**1. Get fastText and apply the patches.** The patches were made against commit `1142dc4c4ecbc19cc16eee5cdd28472e689267e6` of facebookresearch/fastText.
```bash
git clone https://github.com/facebookresearch/fastText.git
cd fastText
git checkout 1142dc4c4ecbc19cc16eee5cdd28472e689267e6
git apply ../patches/fix_uniform_init.patch
git apply ../patches/segmentation_v2.patch
make clean && make                     # 'make clean' matters: header files changed
pip install .                          # Python bindings with the patch
pip install subword-nmt==0.3.8 morfessor==2.0.6 huggingface_hub pyarrow scipy pandas matplotlib
cp ../scripts/*.py ../scripts/run_grid.sh .
```

**2. Evaluation data** (into `../data/`, next to the `fastText` folder):
```bash
mkdir -p ../data/rw ../data/card-660
curl -L -o ../data/rw/rw.txt https://raw.githubusercontent.com/mfaruqui/eval-word-vectors/master/data/word-sim/EN-RW-STANFORD.txt
curl -L -o ../data/card-660/dataset.tsv https://pilehvar.github.io/card-660/dataset.tsv
curl -L -o ../data/questions-words.txt https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt
```
The Stanford RW file is the original dataset of Luong et al. (2013), taken from a mirror because the Stanford download was unavailable.

**3. Corpus** (about 7 minutes, downloads 41 files one at a time):
```bash
python prepare_wiki.py --out ../data/wiki_bal.txt
```
This draws 5% of the articles of the `20231101.en` Wikipedia snapshot at random (seed 0), shuffles them and cuts the result to 124,301,826 tokens, the size of `fil9`. The text is cleaned like `fil9` was cleaned by `wikifil.pl`.

**4. Train and evaluate:**
```bash
bash run_grid.sh 0 1 2
```
For each seed, this trains the word-only baseline, 10 char n-gram ranges and 8 BPE/Morfessor configurations, builds the segmentations once (from the seed-0 vocabulary), and appends the evaluation to `../results/results_bal.csv`. Finished models are skipped, so the script can be stopped and restarted. Training settings: `skipgram -dim 100 -epoch 5 -ws 5 -neg 5 -minCount 5` (other options at fastText defaults), with `-seed` 0, 1 and 2.

**5. Figures and tables:**
```bash
python analysis/analyse.py results/results_bal.csv
```

## Data and licences

- Training data: English Wikipedia (snapshot 2023-11-01, Hugging Face dataset `wikimedia/wikipedia`), CC BY-SA.
- Evaluation: Stanford Rare Word (Luong et al., 2013), Card-660 (Pilehvar et al., 2018), Google analogy set (Mikolov et al., 2013).
- fastText (Meta, MIT licence), subword-nmt (MIT licence), Morfessor 2.0 (BSD licence).

Large files (corpus, models, segmentations) are not included; all of them are recreated by the steps above.

## Use of AI assistance

The fastText patches and the scripts in this repository were written with the help of Claude (Anthropic), a large language model, and were reviewed, run and checked by the author. See the DSECT statement in the thesis for details.
