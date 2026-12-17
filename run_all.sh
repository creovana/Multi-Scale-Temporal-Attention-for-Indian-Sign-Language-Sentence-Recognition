#!/bin/bash
# Run all 5 models and 5 remove-one ablations on the 10 shared folds (resumable; safe to re-run after an interruption).
# Usage: ./run_all.sh FEATURES_DIR RUNS_DIR [N_WORKERS=2] [EPOCHS=60]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; DATA="$(cd "$1" && pwd)"; RUNS="$2"; NW="${3:-2}"; EP="${4:-60}"
mkdir -p "$RUNS"; RUNS="$(cd "$RUNS" && pwd)"
JOBS=( "model|AMTF-KP" "model|Transformer (single-scale)" "model|BiLSTM" "model|BiGRU" "model|TCN"
       "ablation|single scale (stride 1 only)" "ablation|no gated fusion (mean)" "ablation|no velocity features" "ablation|no face landmarks" "ablation|no wrist-local hand shape" )
worker() {
  local w=$1 i=0
  for j in "${JOBS[@]}"; do
    kind=${j%%|*}; name=${j#*|}; tag=$(echo "$name" | tr -cd 'A-Za-z0-9-'); out="$RUNS/$([ $kind = model ] && echo cv_m_$tag || echo abl_$tag)"
    if [ $((i % NW)) -eq $w ] && [ ! -f "$out/predictions.csv" ]; then
      echo "[worker $w] $kind: $name"
      python3 "$HERE/run_one.py" --data "$DATA" --kind $kind --name "$name" --out "$out" --epochs "$EP" >> "$out.run.log" 2>&1
    fi
    i=$((i+1))
  done
}
for w in $(seq 0 $((NW-1))); do worker $w & done; wait
echo "All runs finished. Next: python3 $HERE/isl_analyse.py $RUNS results $DATA"
