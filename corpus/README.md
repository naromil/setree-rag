# corpus/

Downloaded benchmark corpora live here. Everything in this directory is
git-ignored (see `.gitignore`); only this README and the `.gitignore` are
committed. Corpora are fetched by `scripts/fetch_benchmark_corpus.sh`.

## Current corpus: eng_news_2025_100K

Provenance: Leipzig Corpora Collection, Wortschatz project.

- Archive: https://downloads.wortschatz-leipzig.de/corpora/eng_news_2025_100K.tar.gz
- License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Required attribution when used in published work:
  Goldhahn, Eckart & Quasthoff (2012), "Building Large Monolingual
  Dictionaries at the Leipzig Corpora Collection", LREC 2012.
- Archive layout: `<corpus>/<corpus>-sentences.txt`, lines `ID<TAB>sentence`
  (UTF-8, LF, no BOM; sentences may contain tabs/quotes).
- Data quality: upstream contains occasional non-English/mojibake lines
  (informational only — the file is still valid UTF-8).

Extraction (subdir-agnostic):

    tar --wildcards -xzf eng_news_2025_100K.tar.gz --to-stdout '*-sentences.txt' | cut -f2-

## Fetching

    scripts/fetch_benchmark_corpus.sh                # default 100K corpus
    scripts/fetch_benchmark_corpus.sh --size 10K     # small/fast check (~4.88 MiB)
    scripts/fetch_benchmark_corpus.sh --force        # refetch even if present

Output: `corpus/eng_news_2025_100K/sentences.txt` (one sentence per line).

## LoCoMo benchmark dataset

`corpus/locomo/locomo10.json` — the official LoCoMo QA benchmark dataset
(Maharana et al., ACL 2024, Snap Research; MIT license): 10 long multi-session
conversations with QA annotations. Fetched by `scripts/locomo/fetch_locomo.sh`
(pinned sha256); converted to per-conversation setr inputs by
`scripts/locomo/convert.py` (see docs/benchmarks.md).

## Fallback (not yet implemented)

Tatoeba CC0 export: https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences_CC0.tsv.bz2
(~1.2 MiB, CC0, lines `id<TAB>lang<TAB>text`; extract with `bunzip2 | cut -f3-`).
