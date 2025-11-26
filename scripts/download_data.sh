#!/usr/bin/env bash
set -euo pipefail

# Purpose:
# - Create a standard data/ layout and place your FASTA files there.
# - This is a convenience wrapper. If your files are already local, it will just copy/move them.
#
# Usage examples:
#   # If you already have files locally:
#   ./scripts/download_data.sh --pos_train /path/AMPlify_AMP_train_balanced.fa \
#                              --neg_train /path/AMPlify_non_AMP_train_balanced.fa \
#                              --pos_test  /path/AMPlify_AMP_test_balanced.fa \
#                              --neg_test  /path/AMPlify_non_AMP_test_balanced.fa
#
#   # OR edit the URL section below and uncomment the wget lines to fetch from remote sources.

DATA_DIR="../data"
mkdir -p "${DATA_DIR}"

POS_TRAIN=""
NEG_TRAIN=""
POS_TEST=""
NEG_TEST=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pos_train) POS_TRAIN="$2"; shift 2;;
    --neg_train) NEG_TRAIN="$2"; shift 2;;
    --pos_test) POS_TEST="$2"; shift 2;;
    --neg_test) NEG_TEST="$2"; shift 2;;
    *) echo "Unknown arg: $1" >&2; exit 1;;
  esac
done

copy_if_set () {
  local SRC="$1"
  local DEST="$2"
  if [[ -n "${SRC}" ]]; then
    [[ -f "${SRC}" ]] || { echo "File not found: ${SRC}" >&2; exit 1; }
    cp -v "${SRC}" "${DEST}"
  fi
}

# If you have local files, copy them in:
copy_if_set "${POS_TRAIN}" "${DATA_DIR}/_train_balanced.fa"
copy_if_set "${NEG_TRAIN}" "${DATA_DIR}/_train_balanced_nonamp.fa"
copy_if_set "${POS_TEST}"  "${DATA_DIR}/_test_balanced.fa"
copy_if_set "${NEG_TEST}"  "${DATA_DIR}/_test_balanced_nonamp.fa"

# ---- OPTIONAL: DOWNLOAD FROM URLS (uncomment & set URLs) --------------------
# echo "Downloading datasets into ${DATA_DIR} ..."
# wget -O "${DATA_DIR}/_train_balanced.fa"          "https://<YOUR_POS_TRAIN_URL>"
# wget -O "${DATA_DIR}/_train_balanced_nonamp.fa"  "https://<YOUR_NEG_TRAIN_URL>"
# wget -O "${DATA_DIR}/_test_balanced.fa"          "https://<YOUR_POS_TEST_URL>"
# wget -O "${DATA_DIR}/_test_balanced_nonamp.fa"   "https://<YOUR_NEG_TEST_URL>"

echo "Data prepared under: ${DATA_DIR}"
ls -lh "${DATA_DIR}" || true
