#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root. Use an already allocated/available CUDA device.
PYTHON=${PYTHON:-python}
DATA=${DATA:-data/processed_goodreads/goodreads.npz}
FEATURES=${FEATURES:-data/processed_goodreads/aspect_features.npz}
RUNS=${RUNS:-outputs/graph_runs}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for seed in 2026 2027 2028; do
  for weight in 0 0.2; do
    name="lightgcn-s${seed}"
    if [ "$weight" != 0 ]; then name="lightgcn-neg-s${seed}"; fi
    "$PYTHON" -u scripts/train_goodreads_graph.py --data "$DATA" --out "$RUNS/$name" \
      --seed "$seed" --negative-weight "$weight" --epochs 300 --patience 8 \
      > "$RUNS-$name.log" 2>&1
  done
done
"$PYTHON" -u scripts/train_goodreads_graph.py --data "$DATA" --out "$RUNS/mf-s2026" \
  --layers 0 --epochs 300 --patience 8 > "$RUNS-mf-s2026.log" 2>&1
"$PYTHON" -u scripts/run_goodreads_benchmark.py --data "$DATA" --features "$FEATURES" --runs "$RUNS"
