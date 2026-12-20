#!/usr/bin/env bash
set -eo pipefail
student_results="$(cd "$(dirname "$0")" && pwd)"
cd /workspace/SciFill-FluoDB/student-working-copy
export SCIFILL_STUDENT_RESULTS="$student_results/smoke"
export SCIFILL_STUDENT_DATA="$SCIFILL_STUDENT_RESULTS/FluoDB.csv"
export SCIFILL_STUDENT_FLAME="$student_results/FLAME-main"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2 PYTHONDONTWRITEBYTECODE=1
student_python="$student_results/.venv/bin/python"
step() {
  local label="$1"
  shift
  if [[ -f "$SCIFILL_STUDENT_RESULTS/logs/$label.ok" ]]; then return; fi
  printf '%s\n' "$label"
  "$student_python" -u "$@" 2>&1 | tee "$SCIFILL_STUDENT_RESULTS/logs/$label.log"
  touch "$SCIFILL_STUDENT_RESULTS/logs/$label.ok"
}
step 04-analyze analyze_fill.py
step 05-auto auto_threshold.py --write-csv --k 1.2
step 05-auto-k10 auto_threshold.py --write-csv --k 1.0 --out-name train_auto_k10.csv
step 05-select fill_select.py --std-q 0.25 0.15 0.5 0.5 --oversample 3
step 06-baselines baseline_impute.py
step 06-baselines-own baseline_impute.py --suffix _own
for sd in 0 1 2 3 4; do
  step "07-achen-$sd" adapt_achen.py --device cpu --epochs 2 --seed "$sd"
  step "07-gnn-$sd" adapt_gnnacrec.py --device cpu --epochs 2 --seed "$sd"
  step "07-eval-achen-$sd" eval_lit_achen.py --device cpu --seed "$sd"
done
for method in achen gnn; do
  step "07-ensemble-$method" analyze_fill_lit.py --method "$method" --device cpu
  step "07-fill-$method" auto_threshold.py --write-csv --k 1.2 --preds "graph/fill_preds_$method.npz" --out-name "train_$method.csv"
done
step 08-train-ablation train_ablations.py --epochs 2 --eval-every 1 --device cpu
step 08-eval-ablation eval_ablations.py
step 09-exam exam_r2.py
