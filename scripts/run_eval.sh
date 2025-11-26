#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_eval.sh [amplify|protbert] \
#       --checkpoint outputs/protbert/runs/<STAMP>/protbert_best.pt \
#       --pos_test data/_test_balanced.fa \
#       --neg_test data/_test_balanced_nonamp.fa \
#       [--batch_size 64] [--max_len 200] [--seed 42] [--threshold 0.5]
#
# Notes:
# - Saves metrics JSON + y_true.npy/y_prob.npy in outputs/<model>/eval/<STAMP>/
# - Also exports arrays to results/plots/<prefix>_y_true.npy and _y_prob.npy
# - <prefix> defaults to the model name (amplify/protbert)

MODEL="${1:-protbert}"
shift || true

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="outputs/${MODEL}/eval/${STAMP}"
PLOTS_DIR="results/plots"
PREFIX="${MODEL}"

mkdir -p "${OUT_DIR}" "${PLOTS_DIR}"

CHECKPOINT=""
POS_TEST="../data/_test_balanced.fa"
NEG_TEST="../data/_test_balanced_nonamp.fa"
BATCH=64
MAX_LEN=200
SEED=42
THRESHOLD="0.5"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) CHECKPOINT="$2"; shift 2;;
    --pos_test)   POS_TEST="$2"; shift 2;;
    --neg_test)   NEG_TEST="$2"; shift 2;;
    --batch_size) BATCH="$2"; shift 2;;
    --max_len)    MAX_LEN="$2"; shift 2;;
    --seed)       SEED="$2"; shift 2;;
    --threshold)  THRESHOLD="$2"; shift 2;;
    --prefix)     PREFIX="$2"; shift 2;;   # optional override for export prefix
    *) echo "Unknown arg: $1" >&2; exit 1;;
  esac
done

[[ -n "${CHECKPOINT}" ]] || { echo "Provide --checkpoint <path/to/best.pt>" >&2; exit 1; }
[[ -f "${CHECKPOINT}" ]] || { echo "Checkpoint not found: ${CHECKPOINT}" >&2; exit 1; }
[[ -f "${POS_TEST}"   ]] || { echo "Missing POS_TEST: ${POS_TEST}" >&2; exit 1; }
[[ -f "${NEG_TEST}"   ]] || { echo "Missing NEG_TEST: ${NEG_TEST}" >&2; exit 1; }

METRICS_JSON="${OUT_DIR}/metrics.json"

CMD=(python -m src.evaluate
  --model "${MODEL}"
  --checkpoint "${CHECKPOINT}"
  --pos_test "${POS_TEST}"
  --neg_test "${NEG_TEST}"
  --batch_size "${BATCH}"
  --max_len "${MAX_LEN}"
  --seed "${SEED}"
  --out "${METRICS_JSON}"
  --threshold "${THRESHOLD}"
  --export_plots_dir "${PLOTS_DIR}"
  --export_prefix "${PREFIX}"
)

echo "=== Evaluating ${MODEL} ==="
echo "Output dir   : ${OUT_DIR}"
echo "Plots export : ${PLOTS_DIR} (prefix=${PREFIX})"
printf "Command:\n%s\n" "${CMD[*]}" | tee "${OUT_DIR}/eval.log"
"${CMD[@]}" |& tee -a "${OUT_DIR}/eval.log"

echo "Metrics saved to: ${METRICS_JSON}"
echo "Arrays saved to : ${OUT_DIR} and exported to ${PLOTS_DIR} as ${PREFIX}_y_true.npy / ${PREFIX}_y_prob.npy"
