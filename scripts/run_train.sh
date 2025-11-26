#!/usr/bin/env bash
set -euo pipefail

# ==========================================================
# run_train.sh — unified training launcher for AMPlify / ProtBERT
#
# Usage:
#   ./scripts/run_train.sh [amplify|protbert] [extra args]
#
# Example:
#   ./scripts/run_train.sh protbert \
#     --pos_train data/_train_balanced.fa \
#     --neg_train data/_train_balanced_nonamp.fa
#
# Logs, checkpoints, and configs go into:
#   outputs/<model>/runs/<timestamp>/
# A symlink 'outputs/<model>/latest' always points to the newest run.
# ==========================================================

MODEL="${1:-protbert}"
shift || true

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="outputs/${MODEL}"
RUN_DIR="${OUT_ROOT}/runs/${STAMP}"
LOG_FILE="${RUN_DIR}/train.log"
mkdir -p "${RUN_DIR}"

# default dataset paths (override via CLI)
POS_TRAIN="../data/_train_balanced.fa"
NEG_TRAIN="../data/_train_balanced_nonamp.fa"
EPOCHS=15
BATCH=32
LR="2e-5"
MAX_LEN=200
SEED=42

# parse additional CLI args
while [[ $# -gt 0 ]]; do
  case "$1" in
    --pos_train) POS_TRAIN="$2"; shift 2;;
    --neg_train) NEG_TRAIN="$2"; shift 2;;
    --epochs)    EPOCHS="$2"; shift 2;;
    --batch_size)BATCH="$2"; shift 2;;
    --lr)        LR="$2"; shift 2;;
    --max_len)   MAX_LEN="$2"; shift 2;;
    --seed)      SEED="$2"; shift 2;;
    *) echo "Unknown arg: $1" >&2; exit 1;;
  esac
done

# Validate data files
[[ -f "${POS_TRAIN}" ]] || { echo "Missing file: ${POS_TRAIN}" >&2; exit 1; }
[[ -f "${NEG_TRAIN}" ]] || { echo "Missing file: ${NEG_TRAIN}" >&2; exit 1; }

CHECKPOINT_PATH="${RUN_DIR}/${MODEL}_best.pt"

# Construct command
CMD=(python -m src.train
  --model "${MODEL}"
  --pos_train "${POS_TRAIN}"
  --neg_train "${NEG_TRAIN}"
  --epochs "${EPOCHS}"
  --batch_size "${BATCH}"
  --lr "${LR}"
  --max_len "${MAX_LEN}"
  --seed "${SEED}"
  --out_dir "${RUN_DIR}"
)

echo "=== Training ${MODEL} ==="
echo "Run directory : ${RUN_DIR}"
echo "Log file      : ${LOG_FILE}"
printf "Command:\n%s\n" "${CMD[*]}" | tee "${LOG_FILE}"

# Run and tee output to log file
"${CMD[@]}" |& tee -a "${LOG_FILE}"

# ==========================================================
# Update latest symlink
# ==========================================================
if command -v ln >/dev/null 2>&1; then
  ln -sfn "${RUN_DIR}" "${OUT_ROOT}/latest"
  echo "Updated symlink: ${OUT_ROOT}/latest → ${RUN_DIR}"
else
  # fallback for Windows
  rm -rf "${OUT_ROOT}/latest"
  cp -r "${RUN_DIR}" "${OUT_ROOT}/latest"
  echo "Copied latest run to: ${OUT_ROOT}/latest"
fi

echo
echo "✅ Training completed for ${MODEL}"
echo "Best checkpoint: ${CHECKPOINT_PATH}"
echo
echo "➡️  To evaluate and export plots, run:"
echo "   ./scripts/run_eval.sh ${MODEL} --checkpoint ${CHECKPOINT_PATH}"
echo
echo "➡️  To visualize all results:"
echo "   python -m src.plot --logs_dir results/logs --plots_dir results/plots --prefix ${MODEL}"
