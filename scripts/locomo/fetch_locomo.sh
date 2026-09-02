#!/usr/bin/env bash
#
# fetch_locomo.sh — download the LoCoMo benchmark dataset (locomo10.json) from
# the official snap-research/locomo repository into <repo>/corpus/locomo/.
#
# The dataset is intentionally NOT committed to the repo (corpus/ is
# git-ignored); this script is how the route-1 LoCoMo harness obtains it.
#
# Provenance: Adyasha Maharana et al., "Evaluating Very Long-Term Conversational
#   Memory of LLM Agents" (ACL 2024), Snap Research.
#   https://github.com/snap-research/locomo
#   Archive: https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
# License: MIT (see the repo's LICENSE.txt). Attribution when used in published
#   work: cite Maharana et al. (2024).
#
# Dataset shape: 10 long multi-session conversations; each sample has
#   conversation (sessions of turns with dia_id/speaker/text, optional image
#   refs), qa annotations (question/answer/category/evidence dia_ids), plus
#   observation/session_summary/event_summary.
#
# Usage: fetch_locomo.sh [--force]
#   --force   refetch even when corpus/locomo/locomo10.json already exists
#
# Default destination: <repo>/corpus/locomo/locomo10.json

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

URL="https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
OUT_DIR="${REPO_ROOT}/corpus/locomo"
TARGET="${OUT_DIR}/locomo10.json"

# Pinned sha256 (verified after download, before rename): if the upstream file
# is ever regenerated under the same URL, a mismatch fails loudly instead of
# silently changing the benchmark input.
EXPECTED_SHA256="79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"

FORCE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1 ;;
        *) echo "usage: fetch_locomo.sh [--force]" >&2; exit 1 ;;
    esac
    shift
done

mkdir -p "${OUT_DIR}"

if [[ -s "${TARGET}" && "${FORCE}" -eq 0 ]]; then
    echo "already present: ${TARGET} (use --force to refetch)"
    exit 0
fi

TMP_DIR="$(mktemp -d "${OUT_DIR}/.tmp.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT
TMP_FILE="${TMP_DIR}/locomo10.json"

# curl if available, else fall back to python3 (deterministic either way).
fetch() { # fetch <url> <dest>
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 --retry-delay 2 -o "$2" "$1"
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$1" "$2"
    else
        echo "error: need curl or python3 to download" >&2
        exit 1
    fi
}

echo "downloading ${URL}"
fetch "${URL}" "${TMP_FILE}"

ACTUAL_SHA256="$(sha256sum "${TMP_FILE}" | cut -d' ' -f1)"
if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
    echo "error: sha256 mismatch — expected ${EXPECTED_SHA256}, got ${ACTUAL_SHA256}" >&2
    exit 1
fi

# Sanity: the dataset is a JSON array of exactly 10 conversations.
SAMPLE_COUNT="$(python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "${TMP_FILE}")"
if [[ "${SAMPLE_COUNT}" != "10" ]]; then
    echo "error: expected 10 conversations, got ${SAMPLE_COUNT}" >&2
    exit 1
fi

mv "${TMP_FILE}" "${TARGET}" # atomic rename into place (trap cleans the temp dir)

echo "done. ${SAMPLE_COUNT} conversations -> ${TARGET}"
