#!/usr/bin/env bash
# Full experiment grid on the balanced corpus: 19 configurations per seed,
# then evaluation of that seed's models.
#
# Usage (from thesis/fastText):
#   bash run_grid.sh 0          # first run (seed 0)
#   bash run_grid.sh 1 2        # extra seeds, e.g. overnight
#
# Existing models are skipped, so you can stop (Ctrl+C) and restart safely.
# Layout:  ../data/wiki_bal.txt   corpus (from prepare_wiki.py)
#          ../models_bal/         models (.vec files are deleted, .bin kept)
#          ../segs_bal/           BPE / Morfessor segmentations (made once, from seed 0)
#          ../logs_bal/           one training log per model
#          ../results/results_bal.csv

CORPUS=../data/wiki_bal.txt
MODELS=../models_bal
SEGS=../segs_bal
LOGS=../logs_bal
RESULTS=../results/results_bal.csv
EVAL_DATA="--rw ../data/rw/rw.txt --card ../data/card-660/dataset.tsv --analogy ../data/questions-words.txt"
T=$(sysctl -n hw.ncpu)
COMMON="-dim 100 -epoch 5 -ws 5 -neg 5 -minCount 5 -thread $T -verbose 1"

[ -f "$CORPUS" ] || { echo "!!! $CORPUS not found - run prepare_wiki.py first"; exit 1; }
mkdir -p "$MODELS" "$LOGS" "$(dirname "$RESULTS")"
[ $# -eq 0 ] && set -- 0

train() {  # train <name> <seed> <extra fastText options...>
  local name=$1 seed=$2; shift 2
  if [ -f "$MODELS/$name.bin" ]; then echo "skip $name (exists)"; return; fi
  echo "=== $name  started $(date +%H:%M)"
  local start=$(date +%s)
  caffeinate -i ./fasttext skipgram -input "$CORPUS" -output "$MODELS/$name" $COMMON -seed "$seed" "$@" \
    > "$LOGS/$name.log" 2>&1 || { echo "!!! $name failed, see $LOGS/$name.log"; return; }
  rm -f "$MODELS/$name.vec"
  echo "    done in $(( ($(date +%s) - start) / 60 )) min"
}

for seed in "$@"; do
  sfx=""; [ "$seed" != "0" ] && sfx="_s$seed"

  # 1) baseline + char n-gram ranges (11 models)
  train "sg_word$sfx" "$seed" -maxn 0
  for r in "1 3" "2 2" "2 4" "2 7" "3 3" "3 6" "4 4" "4 8" "5 5" "6 6"; do
    read minn maxn <<< "$r"
    train "sg_${minn}_${maxn}$sfx" "$seed" -minn "$minn" -maxn "$maxn"
  done

  # 2) segmentations, made once from the seed-0 vocabulary
  if [ ! -f "$SEGS/morf.txt" ]; then
    [ -f "$MODELS/sg_word.bin" ] || { echo "!!! need $MODELS/sg_word.bin (run seed 0 first)"; exit 1; }
    echo "=== building BPE / Morfessor segmentations  started $(date +%H:%M)"
    python segment.py --vocab-model "$MODELS/sg_word.bin" $EVAL_DATA \
      --bpe 1000 8000 32000 --morfessor --out "$SEGS" | tee "$LOGS/segment.log"
  fi

  # 3) BPE / Morfessor (8 models): name  segfile  mode  markers
  for c in "bpe1000         bpe_1000   replace 1" \
           "bpe8000         bpe_8000   replace 1" \
           "bpe32000        bpe_32000  replace 1" \
           "morf            morf       replace 1" \
           "bpe8000_nomark  bpe_8000   replace 0" \
           "morf_nomark     morf       replace 0" \
           "bpe8000_add36   bpe_8000   add     1" \
           "morf_add36      morf       add     1"; do
    read name seg mode mk <<< "$c"
    train "$name$sfx" "$seed" -segFile "$SEGS/$seg.txt" -segMode "$mode" -segMarkers "$mk" -minn 3 -maxn 6
  done

  # 4) evaluate this seed's models (appends to results_bal.csv)
  if [ "$seed" = "0" ]; then
    models=$(ls "$MODELS"/*.bin | grep -v '_s[0-9]*\.bin$')
  else
    models=$(ls "$MODELS"/*_s"$seed".bin)
  fi
  echo "=== evaluating seed $seed  started $(date +%H:%M)"
  python evaluate.py $models $EVAL_DATA --out "$RESULTS" > "$LOGS/eval_seed$seed.log"
  echo "    results appended to $RESULTS"
done
echo "grid finished $(date +%H:%M)"
