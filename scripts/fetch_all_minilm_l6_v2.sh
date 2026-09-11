#!/usr/bin/env bash
#
# fetch_all_minilm_l6_v2.sh — deterministically download the all-MiniLM-L6-v2
# ONNX model (and vocab, if missing) to the vendored asset directory.
#
# The .onnx (~90MB unoptimized export) is intentionally NOT committed to the repo;
# this script is how the build/runtime obtains it. The 190KB vocab.txt IS committed
# (see libs/embed/assets/all-minilm-l6-v2/vocab.txt) so this script is idempotent
# and skips it when already present.
#
# Source: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
#   - model:  onnx/model.onnx   (single output `last_hidden_state`, 384-dim)
#   - vocab:  vocab.txt         (30,522-entry WordPiece vocabulary)
# The exact config matched (tokenizer.json / tokenizer_config.json / config.json
# from the same repo) is documented in
#   libs/embed/src/wordpiece_tokenizer.cpp
#
# Default destination: <repo>/libs/embed/assets/all-minilm-l6-v2/
# Override with: SETR_ALL_MINILM_ASSET_DIR=<dir>

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSET_DIR="${SETR_ALL_MINILM_ASSET_DIR:-${REPO_ROOT}/libs/embed/assets/all-minilm-l6-v2}"

BASE_URL="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
MODEL_URL="${BASE_URL}/onnx/model.onnx"
VOCAB_URL="${BASE_URL}/vocab.txt"

MODEL_FILE="${ASSET_DIR}/model.onnx"
VOCAB_FILE="${ASSET_DIR}/vocab.txt"

# curl if available, else fall back to python3 (deterministic either way).
fetch() { # fetch <url> <dest>
    local url="$1" dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --retry-delay 2 -o "${dest}" "${url}"
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c "import urllib.request,sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "${url}" "${dest}"
    else
        echo "error: need either curl or python3 to download" >&2
        exit 1
    fi
}

fetch_atomic() { # fetch_atomic <url> <dest> — atomic via mktemp + mv (mirrors fetch_benchmark_corpus.sh)
    local url="$1" dest="$2"
    local tmp_dir tmp_file
    tmp_dir="$(mktemp -d "${ASSET_DIR}/.tmp.XXXXXX")"
    tmp_file="${tmp_dir}/$(basename "${dest}")"
    trap "rm -rf \"${tmp_dir}\"" EXIT
    fetch "${url}" "${tmp_file}"
    if [[ ! -s "${tmp_file}" ]]; then
        echo "error: downloaded file is empty: ${tmp_file}" >&2
        exit 1
    fi
    mv "${tmp_file}" "${dest}"
    rm -rf "${tmp_dir}"
    trap - EXIT
}

mkdir -p "${ASSET_DIR}"

if [[ -s "${VOCAB_FILE}" ]]; then
    echo "vocab already present: ${VOCAB_FILE}"
else
    echo "downloading vocab.txt -> ${VOCAB_FILE}"
    fetch_atomic "${VOCAB_URL}" "${VOCAB_FILE}"
fi

if [[ -s "${MODEL_FILE}" ]]; then
    echo "model already present: ${MODEL_FILE}"
else
    echo "downloading model.onnx -> ${MODEL_FILE}"
    fetch_atomic "${MODEL_URL}" "${MODEL_FILE}"
fi

echo "done. model: ${MODEL_FILE}"
