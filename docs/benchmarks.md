# SETree — Benchmarks (E15 + E14 harness)

`setr-benchmark` (`apps/benchmark`) is the E15 benchmark harness: an apps-side wiring point (ADR-0007 Consequence 3 — apps are the sole wiring points) that binds the concrete `OnnxEmbedder`, `SqliteTreeStore`, and a Target LLM to `core::retrieve`/`assemble_context` and `maintain::build_tree`, then drives a per-size ladder over a real corpus. It exposes no MCP surface. This document covers what it measures, its CLI, and how to read its outputs.

## Overview

The harness answers two questions on one run:

- **E15 — when does exact kNN force HNSW?** Each rung builds a tree at size `n` (a cumulative corpus prefix) with exact kNN clustering and reports embed/build/total wall time and peak RSS. A rung is flagged when any HNSW-mandatory clause fires; the largest unflagged rung is the exact-kNN ceiling (docs/future-work.md §C.1 (HNSW), ADR-0006 slice-4f amendment).
- **E14 — the latency proof.** Per rung, held-out queries are embedded once and run through `retrieve` + `assemble_context`; the E14 verdict (PASS iff `query_total` P50 ≤ 100 ms and P99 ≤ 1000 ms) turns the analytic budget (ADR-0005 §5) into a measurement.

Deterministic by construction: the corpus reader, the stub drafts, and `build_tree`'s clustering all tie-break toward the lowest id, so two runs produce identical tree-shape columns (timings vary). By default the Target LLM is a deterministic `StubLlm`; `--llm-base-url` switches to the OpenAI-compatible client.

## Corpus

The default corpus is the Leipzig Corpora Collection `eng_news_2025_100K`: **100,000 sentences, ~11.4 MB** extracted, read from `corpus/eng_news_2025_100K/sentences.txt` (one sentence per line, no IDs).

- **Provenance:** Leipzig Corpora Collection, Wortschatz project — https://downloads.wortschatz-leipzig.de/corpora/eng_news_2025_100K.tar.gz (URL pattern `{lang}_{source}_{year}_{size}.tar.gz`; any Leipzig size such as 10K/30K/100K/300K works).
- **License:** CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Required attribution when the corpus is used in published work: Goldhahn, Eckart & Quasthoff (2012), "Building Large Monolingual Dictionaries at the Leipzig Corpora Collection", LREC 2012.
- **Integrity:** the fetch script pins the tarball sha256 — `281ddae93167a33547fd6cc617e13e4fce216d685b5b79c01ce35a26199e9d2c` — verified after `gzip -t` and before extraction; a mismatch fails loudly instead of silently changing the benchmark input.
- **Data quality (informational):** upstream contains occasional non-English/mojibake lines; the file is still valid UTF-8.

Fetching (corpora are git-ignored — only `corpus/README.md` and `corpus/.gitignore` are committed):

```sh
./scripts/fetch_benchmark_corpus.sh            # default 100K corpus
./scripts/fetch_benchmark_corpus.sh --size 10K # small/fast connectivity check (~4.88 MiB)
./scripts/fetch_benchmark_corpus.sh --force    # refetch even if present
```

**Reader contract** (`apps/benchmark/corpus.cpp`): every `*.txt` file under `--corpus-dir` is read into one assertion list — files sorted by name, then line order. Blank/whitespace-only lines are skipped; a trailing `\r` is trimmed (CRLF tolerance); a leading `ID<TAB>` prefix is stripped **only when the prefix is all digits** (the Leipzig layout). One-line caveat: a user line like `2025<TAB>Sales report` loses its prefix — digits cannot tell an id from a sentence-leading year. A missing/unreadable directory or file fails fast (a half-read corpus would silently skew every rung). `--generate <n>` replaces the corpus with `n` deterministic synthetic sentences in a temp dir (smoke/CI; removed at exit).

## CLI reference

```
Usage: setr-benchmark [options]

Options:
  --corpus-dir <dir>   directory of *.txt corpus files (default: corpus/eng_news_2025_100K)
  --ladder <csv>       ascending comma-separated rung sizes (default: 100,500,1000,2000,5000,10000,12500,25000,50000)
  --out <dir>          output directory: results.csv + one tree_<n>.db per rung (default: bench-out)
  --queries <n>        held-out queries per rung (default: 100)
  --repeat <n>         retrieve repeats per query; the first (cold) is dropped (default: 30)
  --budget <n>         retrieve context budget in tokens (default: 4096)
  --build-budget <s>   build wall-time budget in seconds (default: 600)
  --mem-budget <MiB>   peak-RSS budget in MiB; 0 = off (default: 12288 = 12 GiB)
  --max-concurrency <n>
                       in-flight LLM summarization calls per build level (default: 0 =
                       auto = up to 256; 1 = serial; >= 2 = explicit cap)
  --generate <n>       write n synthetic sentences to a temp corpus and benchmark that (smoke/CI)
  --smoke              tiny CI run: ladder 100,200; queries 10; repeat 5; --generate 300;
                       out = explicit --out or a temp dir, both removed at exit; prints reader
                       sanity counts; exits 77 when the model asset is absent (ctest SKIP)
  --llm-base-url <url> OpenAI-compatible chat-completions base URL; enables the real LLM
                       instead of the deterministic stub
  --llm-model <name>   model name sent to the LLM endpoint (default: endpoint default)
  --llm-api-key <key>  explicit API key override, for non-shell environments only
                       (default: env SETR_LLM_API_KEY; never echoed in usage or errors)
  --help               show this usage text
```

Notes:

- The ladder must be **strictly ascending** — a non-ascending ladder is a parse error, not a sort (the pipeline processes rungs ascending and the superlinear rule depends on it). The run stops at the first rung that exceeds the corpus size, with a note.
- `--llm-model` / `--llm-api-key` without `--llm-base-url` warn and are ignored (the deterministic stub stays engaged); the API key is never echoed in usage or errors.
- `--max-concurrency` does not change the tree a rung builds: the deferred global summarization pass batches level-by-level on disjoint subtrees, parallel batches are tree-identical to serial (temperature-0 drafts) — only `build_s` moves.
- Exit codes: `0` success; `1` usage error or fatal exception; `77` `--smoke` skip when the model asset is absent (ctest maps it to SKIP).

## Build-path concurrency (`--max-concurrency`)

`--max-concurrency <n>` controls how many LLM summarize calls the build runs in flight (T2: at 50k leaves, `build_s` = 3211.99 s is ~15003 serial round-trips — build time is dominated by LLM latency, not clustering). `0` = auto = up to 256 in-flight (the default — each call is HTTP-bound, ~1 CPU core); `1` = serial, byte-identical to the pre-concurrency path (the determinism oracle for comparison runs); `>= 2` = explicit cap. The knob targets the BUILD path only — `build_s` — and maintenance stays serial regardless. Summarization runs as a single deferred global pass after the hierarchy is built (ADR-0019): each level is a batch of disjoint subtrees, so parallel builds produce the same tree as serial builds (same arena ids, texts, embeddings, tree-shape columns; only timings vary) — because the cluster loop is LLM-free (leaf-centroids) and summarize runs at temperature 0 — so existing tree-shape expectations and the HNSW-mandatory decision are unaffected.

## Ladder semantics

- **Cumulative prefixes.** Rung `n` uses the first `n` corpus lines as its leaf set — every larger rung reuses the smaller ones' prefix, so scaling is measured on nested corpora, not disjoint samples.
- **Per-rung pipeline.** Each rung runs: embed pass over the `n` leaves (timed as `embed_s` — raw embedding throughput) → `maintain::build_tree` with ship-default `BuildOptions` except `max_concurrency` (from `--max-concurrency`) into a **fresh** per-size store `tree_<n>.db` (timed as `build_s` — the pipeline, which re-embeds leaves internally; a stale store is removed first so old trees never leak into the timings or the arena) → arena tallies (`nodes`/`leaves`/`internal`/`depth`/`max_arity` plus `llm_calls`) → memory probes → latency loop → one CSV row.
- **Held-out query pool.** The next `--queries` corpus lines beyond the last built size (on the default ladder over the full 100K corpus: 0-based corpus indices 50,000–50,099, i.e. 1-based lines 50,001–50,100) — the **same** pool for every rung, so the E14 latency verdicts are comparable across sizes. With no held-out lines left, the latency columns are 0.
- **Cold first.** Per query, the first `--repeat` iteration is dropped as cache-warming; percentiles are nearest-rank over the remaining warm repeats. `query_total` = query embed + retrieve + context assembly per repeat; `retrieve_*` excludes the embed.
- **The 12500 rung.** The superlinear clause compares `t(n)` against `t(n/2)` and `t(n/4)` (t = total_s); 12500 = 50000/4 is what makes the clause evaluable at the top rung (on the default ladder it is evaluable at n=2000 and n=50000). Without it the rule could never be checked at the largest size.

## Outputs

`--out` (default `bench-out/`, git-ignored) receives `results.csv` and one `tree_<n>.db` per rung (SQLite TreeStore — the exact tree that rung built).

**results.csv** — one row per rung, this exact header:

```
n,embed_s,build_s,total_s,rss_delta_mb,peak_rss_mb,nodes,leaves,internal,depth,max_arity,llm_calls,embed_ms,retrieve_p50_ms,retrieve_p99_ms,retrieve_mean_ms,query_total_p50_ms,query_total_p99_ms,query_total_mean_ms,context_chars
```

| Column | Meaning |
|---|---|
| `n` | rung size (corpus lines) |
| `embed_s` | embed-pass wall time for the `n` leaves (raw embedding throughput) |
| `build_s` | `build_tree` wall time (pipeline incl. internal re-embedding) |
| `total_s` | rung wall time, embed start → after the latency loop |
| `rss_delta_mb` | steady-state RSS after build minus before embed |
| `peak_rss_mb` | sampler peak during embed + build |
| `nodes` / `leaves` / `internal` | arena tallies (`leaves` == `n`) |
| `depth` | root subtree depth |
| `max_arity` | largest child count over all nodes |
| `llm_calls` | summarizer calls during build (stub or real LLM) |
| `embed_ms` | mean query-embed time per held-out query |
| `retrieve_p50/p99/mean_ms` | `retrieve` + `assemble_context`, warm repeats |
| `query_total_p50/p99/mean_ms` | query embed + retrieve per repeat — the E14 verdict columns |
| `context_chars` | mean assembled context size in characters |

**stdout** — a machine line (`arch | hw threads | mem total`), the corpus line, the LLM line, a per-rung table (rung, embed_s, ms/sent, build_s, total_s, rss_delta, peak_rss, nodes, max_ar, depth, llm_calls, retr_p50, retr_p99, q_p50, q_p99, e14, flags), then the **HNSW-mandatory decision**:

- per-rung `FLAG (reason)` lines when any clause holds — `build_time` (`build_s` > `--build-budget`, 600 s default), `superlinear <ratio>x` (`t(n)` ≥ 3.5 × `t(n/2)`, t = total_s, with both `n/2` and `n/4` on the ladder), `rss` (`peak_rss_mb` > `--mem-budget`, 12 GiB default; `0` = off) — or `no rung flagged`;
- **exact-kNN ceiling** — the largest unflagged rung ("none — HNSW is mandatory from the smallest rung (n=…)" if even the first rung flags; "none — no rung evaluated" on an empty ladder);
- **E14 verdict per rung** in the table: `PASS` iff `query_total` P50 ≤ 100 ms AND P99 ≤ 1000 ms; `FAIL` otherwise; `n/a` when latency was not measured (`--repeat 1`, or no held-out lines).

## Memory

The exact-kNN kNN graph is built **top-k per row, with no materialized matrix**: `knn_graph` in `libs/maintain/src/clustering.cpp` computes cosine on the fly (`dot/(norm_i·norm_j)` in double) and keeps only the top-k neighbours per row, so it holds an **O(n·k)-edge adjacency** and never an `n × n` similarity matrix (`clustering.cpp:88-91` — "no materialized unit vectors, no n×n similarity matrix"). The function `pairwise_similarities` still present at `clustering.cpp:23-33` is `[[maybe_unused]]` dead code with zero callers — it is not on any live path.

**Historical (measured before `e90b932`, 2026-08-26):** the `n × n` matrix account is retained because the recorded ladder below was measured WITH it — the 10.04 GB peak @ 50k (`bench-out/decision.txt`, and the ladder table below) predates the top-k rewrite that removed the matrix. No ladder has been re-measured since, so those RSS figures over-state the current build's memory.

`peak_rss_mb` comes from a background sampler reading `/proc/self/status` `VmRSS` at ~100 ms cadence during each rung's embed + build phases (a read failure warns once, names the excluded metric, and ends sampling — a silent 0 is never acceptable). `rss_delta_mb` is the steady-state delta (after build − before embed).

**Practical consequence:** the matrix is gone, so the ladder's RSS is no longer driven by an `n × n` allocation — the pre-`e90b932` 10.04 GB peak is the only recorded figure and must be re-measured before it is trusted (the tree arena, leaf embeddings, and ONNX runtime now dominate). On smaller machines, reduce the ladder (`--ladder 100,500,1000,2000,5000`), or benchmark the 10K corpus (`--corpus-dir corpus/eng_news_2025_10K` with a matching ladder).

## Re-running

```sh
# Release build is MANDATORY — Debug builds distort timings (sanitizers, no optimization)
./scripts/fetch_benchmark_corpus.sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release

# full ladder 100 → 50,000, results into bench-out/ (git-ignored)
./build-release/apps/benchmark/setr-benchmark
```

The embedder model asset must be present (`scripts/fetch_all_minilm_l6_v2.sh`) — without it the app fails, and `--smoke` exits 77 so asset-less CI stays green. `--smoke` is the ctest target `setr_benchmark_smoke` (ladder 100,200; queries 10; repeat 5; `--generate 300`; its out dir is removed at exit).

## Full-ladder run (Phase 5.2) — DONE
> **Freshness (2026-08-27):** timings below (e.g. 3211.99 s at 50k, peak 10.04 GB) and RSS/build curve predate 9bc6a23 (calibration: fidelity_baseline → faithfulness, absolute epsilon) and e90b932 (gapped-arena remap + children() const-ref perf) — a rerun will shift. Context-window handling is now via `TargetLLM::context_window()` (`libs/maintain/include/setr/maintain/target_llm.hpp:71-72`), consumed by the summarizer's input truncation (`libs/maintain/src/summarize_draft.cpp`).

Full Release ladder on `eng_news_2025_100K`, run 2026-08-09 (rungs 100–25000) and 2026-08-10 (rung 50000) on x86_64 / 12 hw threads / 15.4 GiB, deterministic `StubLlm`. All 9 rungs measured; the table below is the in-repo record of that run. `bench-out/` is git-ignored and its contents are whatever the MOST RECENT run left there — do not read it as the record of this table: as of 2026-09-10 `bench-out/results.csv` holds a later, partial 6-rung run (n = 100..10000, mtime 2026-08-24, different `nodes`/`max_arity` columns than the table below) and no 12500/25000/50000 rows exist, though the large `tree_<n>.db` files from the 2026-08 run are still present. Re-running the full ladder is a future-work item (docs/future-work.md §E). `query_total` = query embed + retrieve + context assembly (the E14 verdict columns):

| n | build_s | total_s | peak_rss_mb | nodes | max_arity | q_p50_ms | q_p99_ms | E14 |
|---|---|---|---|---|---|---|---|---|
| 100 | 0.99 | 21.83 | 179.5 | 131 | 7 | 5.78 | 17.34 | PASS |
| 500 | 7.41 | 30.34 | 179.7 | 661 | 7 | 5.55 | 16.45 | PASS |
| 1000 | 13.92 | 42.06 | 179.7 | 1300 | 7 | 6.14 | 16.53 | PASS |
| 2000 | 32.10 | 67.11 | 189.1 | 2599 | 7 | 6.44 | 17.87 | PASS |
| 5000 | 105.04 | 166.75 | 296.0 | 6505 | 7 | 7.56 | 21.36 | PASS |
| 10000 | 264.98 | 365.52 | 617.0 | 13019 | 7 | 6.69 | 21.55 | PASS |
| 12500 | 371.93 | 472.91 | 840.9 | 16241 | 7 | 6.29 | 16.07 | PASS |
| 25000 | 1121.39 | 1315.68 | 2740.4 | 32439 | 7 | 8.55 | 20.50 | PASS |
| 50000 | 3211.99 | 3433.68 | 10039.6 | 65003 | 7 | 10.53 | 13.63 | PASS |

**HNSW-mandatory decision** (full block in `bench-out/decision.txt`): exact-kNN ceiling **n = 12500** (largest unflagged rung); **HNSW is mandatory from n = 25000** on this machine. Rungs 25000 (1121.4 s) and 50000 (3212.0 s) both tripped the build-budget clause (build_s > 600 s) — the binding trigger. The superlinear clause never fired (t = total_s: t(2000)/t(1000) = 1.596, t(50000)/t(25000) = 2.61, both < 3.5) and the memory clause never fired (peak 10.04 GB @ 50000 < 12 GiB budget). E14: **9/9 PASS** — worst query_total P99 is 21.55 ms @ 10000 vs the 1000 ms budget.

**Reading the curve:** build time is strongly superlinear — consistent with exact kNN's O(n²·d) clustering — a 2× size step costs ~2.3–3.0× build time and the build ratio climbs to ~3.0× by 25000 (2.31 at 1000→2000, 3.01 at 12500→25000) then dips slightly at the top rung (2.86 at 25000→50000) as the quadratic term comes to dominate. Peak RSS tracks the predicted kNN similarity matrix — ~9.3 GiB predicted for 50000² floats vs 10.04 GB observed (arena, embeddings, and the ONNX runtime on top) — and stays under the 12 GiB budget at every rung. Latency is essentially flat across the whole ladder (query_total P50 5.6–10.5 ms, P99 13.6–21.6 ms at every size), so exact kNN buys no latency at these scales; its cost is purely build time and RSS.

**Real-LLM caveat.** The deterministic StubLlm masks one limit that a real LLM would hit: it fills its token budget with no context-window constraint (drafts capped at 4·B−12 chars for the output budget B), while a live model's window is finite. The summarizer's per-call INPUT total M is uncapped in the default configuration (`libs/maintain/src/summarize_draft.cpp:352-360` sums it over the children; input truncation only engages when the Target LLM reports a finite window — `llm.context_window()` defaults to unbounded/SIZE_MAX at both `target_llm.hpp` and `apps/server/native/config.hpp`, so it is off unless the operator sets `context_window`) and summary length grows ~4.3–4.5× per level, so a real-LLM build's top-level calls exceed common 128k–200k context windows above ~10–25k leaves — the root call alone needs a 1,395,462-token input window at 50k (726,181 at 25k; 294,914 even at 10k). The historical 9-rung full-ladder run above was UNCAPPED: `summary_token_cap` defaulted to 0 at that time, so every draft was asked against the raw M; the ship default now caps summaries at 100 tokens (soft budget, `kDefaultSummaryTokenCap`) — an ASK about the OUTPUT, not an input truncation, so the input-window numbers above stand for the default (unbounded-window) configuration; with a finite `context_window` set, the inputs are instead hard-truncated to fit (ADR-0017 §8), which bounds the window but costs the tail children their text. Re-running now changes the summary-length-derived artifacts — `context_chars` and, where capped drafts re-embed differently, the tree-shape columns (the smoke rung 200 shifts 247/47/3 → 251/51/4) — while the E14 verdicts and the HNSW-mandatory decision do not depend on summary length and are expected to stand. See future-work item C5 (docs/future-work.md) for the measured detail and remaining candidate fixes.

Historical smoke sanity check (pre-Release, existing Debug build; synthetic `--generate 300` corpus — **not** the Leipzig corpus, **not** a Release measurement), preserved verbatim:

| n | build_s | peak_rss_mb | query_total_p50_ms | query_total_p99_ms | e14 |
|---|---|---|---|---|---|
| 100 | 2.14 | 529.6 | 15.16 | 36.72 | PASS |
| 200 | 4.65 | 628.6 | 18.86 | 32.11 | PASS |

Full rows, verbatim: `100,0.725721,2.14114,3.48199,120.414,529.562,124,100,24,3,7,24,9.50368,8.99599,17.248,10.3724,15.1633,36.7188,19.876,9418.7` and `200,1.85979,4.65461,7.1074,63.3047,628.641,247,200,47,3,7,47,8.12753,9.54276,21.4591,10.3971,18.8575,32.1103,18.5246,17229`.


## LoCoMo QA benchmark (route-1 harness)

`scripts/locomo/` runs the official LoCoMo QA benchmark (Maharana et al., ACL 2024 —
10 long multi-session conversations, 1,986 QA pairs) against the **MCP server** instead
of a bespoke retriever: one setr tree per conversation (dialog turns as assertions,
`setr_build`), retrieval via `setr_retrieve`, answer generation via any
OpenAI-compatible endpoint, scored with the official `task_eval` metrics.

```sh
./scripts/locomo/fetch_locomo.sh       # corpus/locomo/locomo10.json (pinned sha256)
python3 scripts/locomo/convert.py      # per-conversation assertions/turns/qa inputs
cmake --build build-release --target setr_engine   # engine lib for the merged app's mcp role
scripts/locomo/run_locomo.py --llm-base-url <url> --llm-model <name> [--gen]
```

- **Retrieval per token budget** (default sweep 256–4096): `hit@budget` (gold
  evidence turn retrieved), official evidence recall (`|evidence ∩ retrieved| /
  |evidence|`), official `has_answer` recall (gold answer's token sequence in the
  context). The setr surface returns budget-bounded context, not a ranked top-k,
  so the official R@K is approximated by the budget curve.
- **Generation (`--gen`)**: the official gpt-utils prompts verbatim; F1 (Porter-
  stemmed, category-1 multi-answer split, category-3 ';'-truncated) and the
  category-5 refusal rule. EM is a bonus (the official pipeline reports F1 only).
- **Category integers are the dataset encoding**: 1=multi-hop, 2=single-hop,
  3=temporal, 4=open-domain, 5=adversarial (verified against the data: 95% of
  category-1 evidence spans multiple sessions; matches `task_eval`'s treatment).
- **Zero Python dependencies**: nltk's PorterStemmer is vendored (Apache-2.0,
  verified 0/23,531 mismatches against the official NLTK test vectors); `regex`
  used when importable, `re` fallback otherwise.
- **Caveats**: build needs a real LLM (like e2e); keep `--max-concurrency` low
  for throttled endpoints; `--no-build --db <tree.db>` reuses an existing tree;
  per-QA generation errors are recorded in the output rows, not fatal.
- **Output**: `bench-out/locomo/<run>/` — per-conversation rows, `summary.json`
  (per-budget × per-category aggregates), `server.log`.

A server defect found while building the harness: readers served an EMPTY tree
after a restart on a non-empty db (the published snapshot was initialized empty
and only republished after the first mutation drain). Fixed in
the former `apps/mcp-server/main.cpp` (now `apps/server/native/engine_api.cpp`) — the loaded
tree is published as the initial snapshot.
