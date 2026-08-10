#!/usr/bin/env bash
#
# fetch_benchmark_corpus.sh — download a Leipzig Corpora Collection sentence
# corpus (default: eng_news_2025_100K) and extract the plain sentences to
# <repo>/corpus/<corpus>/sentences.txt (one sentence per line, no IDs).
#
# The extracted corpus is intentionally NOT committed to the repo; this script
# is how the E15 benchmark slice obtains its input.
#
# Provenance: Leipzig Corpora Collection, Wortschatz project.
#   https://downloads.wortschatz-leipzig.de/corpora/eng_news_2025_100K.tar.gz
#   (URL pattern: {lang}_{source}_{year}_{size}.tar.gz — any Leipzig size such
#   as 10K/30K/100K/300K works; 10K and 100K are the tested sizes)
# Archive layout: <corpus>/<corpus>-sentences.txt, lines "ID<TAB>sentence"
#   (UTF-8, LF, no BOM; sentences may contain tabs/quotes). Extraction is
#   subdir-agnostic: tar --wildcards --to-stdout '*-sentences.txt' | cut -f2-
#
# License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
# Required attribution when the corpus is used in published work:
#   Goldhahn, Eckart & Quasthoff (2012), "Building Large Monolingual
#   Dictionaries at the Leipzig Corpora Collection", LREC 2012.
#
# Fallback (documented only, NOT implemented): Tatoeba CC0 export
#   https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences_CC0.tsv.bz2
#   (~1.2 MiB, CC0, lines "id<TAB>lang<TAB>text"; would use: bunzip2 | cut -f3-)
#
# Usage: fetch_benchmark_corpus.sh [--size 10K|100K] [--force]
#   --size 10K   download the 10K corpus instead of the default 100K
#                (10K is ~4.88 MiB — a small/fast connectivity check)
#   --force      refetch even when corpus/<corpus>/sentences.txt already exists
#
# Default destination: <repo>/corpus/eng_news_2025_100K/sentences.txt

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LANG_CODE="eng"
SOURCE="news"
YEAR="2025"
SIZE="100K"
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1 ;;
        --size)
            if [[ $# -lt 2 ]]; then
                echo "error: --size requires an argument (e.g. 10K or 100K)" >&2
                exit 1
            fi
            SIZE="$2"
            shift
            ;;
        --size=*) SIZE="${1#--size=}" ;;
        -h|--help)
            echo "usage: $0 [--size 10K|100K] [--force]"
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            echo "usage: $0 [--size 10K|100K] [--force]" >&2
            exit 1
            ;;
    esac
    shift
done

if [[ ! "${SIZE}" =~ ^[0-9]+K$ ]]; then
    echo "error: invalid --size '${SIZE}' (expected a Leipzig size like 10K or 100K)" >&2
    exit 1
fi

CORPUS_NAME="${LANG_CODE}_${SOURCE}_${YEAR}_${SIZE}"
TARBALL_URL="https://downloads.wortschatz-leipzig.de/corpora/${CORPUS_NAME}.tar.gz"
OUT_DIR="${REPO_ROOT}/corpus/${CORPUS_NAME}"
TARGET="${OUT_DIR}/sentences.txt"

# Pinned tarball sha256 (verified after gzip -t, before extraction): if Leipzig
# ever regenerates a file under the same URL, a mismatch fails loudly instead of
# silently changing the benchmark input. Sizes without a pin skip the check.
EXPECTED_SHA256=""
if [[ "${SIZE}" == "100K" ]]; then
    EXPECTED_SHA256="281ddae93167a33547fd6cc617e13e4fce216d685b5b79c01ce35a26199e9d2c"
fi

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

mkdir -p "${OUT_DIR}"

if [[ -s "${TARGET}" && "${FORCE}" -eq 0 ]]; then
    echo "corpus already present: ${TARGET}"
    echo "done. (use --force to refetch)"
    exit 0
fi

TMP_DIR="$(mktemp -d "${OUT_DIR}/.tmp.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT
TARBALL="${TMP_DIR}/corpus.tar.gz"

if ! command -v tar >/dev/null 2>&1; then
    echo "error: need tar (GNU; --to-stdout) to extract the corpus" >&2
    exit 1
fi

echo "downloading ${TARBALL_URL}"
fetch "${TARBALL_URL}" "${TARBALL}"
gzip -t "${TARBALL}" # fail fast on a truncated/misrouted download

if [[ -n "${EXPECTED_SHA256}" ]]; then
    ACTUAL_SHA256="$(sha256sum "${TARBALL}" | cut -d' ' -f1)"
    if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
        echo "error: sha256 mismatch for ${TARBALL_URL}" >&2
        echo "  expected: ${EXPECTED_SHA256}" >&2
        echo "  actual:   ${ACTUAL_SHA256}" >&2
        exit 1
    fi
    echo "sha256 ok (${ACTUAL_SHA256})"
fi

echo "extracting sentences -> ${TARGET}"
tar --wildcards -xzf "${TARBALL}" --to-stdout '*-sentences.txt' \
    | cut -f2- > "${TMP_DIR}/sentences.txt"

LINE_COUNT="$(wc -l < "${TMP_DIR}/sentences.txt")"
EXPECTED_COUNT=$(( ${SIZE%K} * 1000 ))
if [[ "${LINE_COUNT}" -lt $(( EXPECTED_COUNT * 90 / 100 )) ]]; then
    echo "error: extracted ${LINE_COUNT} sentences; expected ~${EXPECTED_COUNT} (${TARBALL_URL})" >&2
    exit 1
fi

mv "${TMP_DIR}/sentences.txt" "${TARGET}" # atomic rename into place (trap cleans the tarball)

echo "done. ${LINE_COUNT} sentences -> ${TARGET}"
