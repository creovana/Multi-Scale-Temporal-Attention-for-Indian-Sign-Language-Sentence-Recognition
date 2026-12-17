#!/bin/bash
# Run the complete v22 study (resumable; re-run after an interruption and finished units are skipped).
# Usage: ./run_all_v22.sh FEATURES_DIR RUNS_DIR [N_WORKERS=2]
# Jobs are taken from a shared queue in priority order, so partial results are useful early.
HERE="$(cd "$(dirname "$0")" && pwd)"; DATA="$(cd "$1" && pwd)"; RUNS="$2"; NW="${3:-2}"
mkdir -p "$RUNS/logs" "$RUNS/.lock"; RUNS="$(cd "$RUNS" && pwd)"
JOBS=(
  # protocol|configuration|folds   (folds: number of standard folds; nested: first-last outer fold)
  # standard protocol (the 10 v21 folds): the four pre-declared AMTF-Net++ configurations
  "standard|C3 mean+noface|10" "standard|C1 gated+face|10" "standard|C4 mean+noface+part|10" "standard|C2 mean+face|10"
  # strict protocols
  "style|C3 mean+noface|0" "naming|C3 mean+noface|0"
  # liberal (leaky) protocols - for quantifying evaluation errors only
  "L6_resub|C3 mean+noface|1" "L5_framesplit|C3 mean+noface|5" "L1_globalnorm|C3 mean+noface|5" "L2_oracle|C3 mean+noface|5"
  "L4_clipsplit|C3 mean+noface|5" "L3_augsplit|C3 mean+noface|5"
  # strict nested selection on the 5 outer folds of repeat 1 (split over two jobs)
  "nested|x|0-3" "nested|x|3-5"
  # baselines with the new training strategy
  "standard|Transformer+aug|10" "standard|BiGRU+aug|10"
  # training-strategy ablations (repeat 1 only)
  "standard|C3 -handdrop|5" "standard|C3 -affine|5" "standard|C3 -masked resampling|5" "standard|C3 +mirror|5"
  "standard|BiLSTM+aug|10" "standard|TCN+aug|10"
)
worker() {
  for j in "${JOBS[@]}"; do
    IFS='|' read -r p c nf <<< "$j"; id=$(echo "$j" | tr -cd 'A-Za-z0-9-')
    mkdir "$RUNS/.lock/$id" 2>/dev/null || continue          # another worker owns this job
    echo "[worker $1] $p : $c"
    if [[ $p == nested ]]; then
      python3 "$HERE/run_v22.py" --data "$DATA" --out "$RUNS" --protocol nested --fold_start "${nf%-*}" --max_folds "${nf#*-}" >> "$RUNS/logs/$id.log" 2>&1
    else
      python3 "$HERE/run_v22.py" --data "$DATA" --out "$RUNS" --protocol "$p" --config "$c" --max_folds "${nf:-10}" >> "$RUNS/logs/$id.log" 2>&1
    fi
  done
}
for w in $(seq 1 "$NW"); do worker "$w" & done; wait
rm -rf "$RUNS/.lock"
echo "All runs finished. Next: python3 $HERE/analyse_v22.py $HERE/results/runs $RUNS $HERE/results_v22"
