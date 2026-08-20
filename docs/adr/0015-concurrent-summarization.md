# ADR-0015: Concurrent Summarization — Parallel Per-Level LLM Batches in build_tree

**Status:** Accepted
**Date:** 2026-08-11
**Source:** Phase 3 concurrency slice (thread_pool.hpp: "Phase 2 concurrency slice; Phase 3 runs per-community LLM summarization jobs through it") — benchmark evidence (docs/benchmarks.md full-ladder run) + implementation records
**Resolves:** ADR-0014 Consequence 3's open build-cost question (build time dominated by one LLM summarize per internal node) — the benchmark's build-budget trip at rungs 25000/50000.

## Context

The Phase 5.2 full-ladder benchmark (docs/benchmarks.md, Release, deterministic `StubLlm`) quantifies where build time goes: at n = 50000 leaves, `build_tree` takes **3211.99 s** for 15003 internal nodes — i.e. ~15003 serial LLM summarize calls (ADR-0014 §4), one round-trip after another. The build is dominated by serial LLM round-trips: this is bottleneck T2, and it is exactly the term the build-budget clause trips on (build_s > 600 s at both 25000 and 50000). Exact-kNN/Leiden/clustering time is fixed regardless of LLM concurrency — only the summarization loop can be parallelized.

Two facts make concurrency safe. First, summarize calls run at temperature 0.0 (ADR-0012 §3), so identical prompts produce identical drafts no matter when or on which thread they run. Second, the user decided to parallelize the BUILD PATH ONLY: the maintenance sweep stays serial, because it is step-dependent — a whole-tree fidelity DP after each step (ADR-0009 §2), a shared flagged set, and structural mutations at every step.

The user chose the default "try as many as possible": each in-flight summarize is HTTP-bound work needing ~1 CPU core, so the practical ceiling is a configurable in-flight cap, not machine cores. Encoding: **default 0 = auto = 256 in-flight; 1 = serial (the determinism oracle); ≥ 2 = explicit cap.**

## Decisions

### 1. `BuildOptions.max_concurrency` (size_t, default 0)

A new build knob with three regimes: `0` = auto = at most 256 LLM calls in flight; `1` = serial (byte-identical to the pre-concurrency path — the determinism oracle for tests and diffing); `≥ 2` = explicit in-flight cap. Validation lives with the other BuildOptions guards (fail-fast before any mutation or LLM call, ADR-0014 §1): `max_concurrency` is a count and accepts any value including 0; no new validation is needed beyond the existing option preflight.

### 2. Per-level parallel batch in `build_tree`

When `community_count > 1 && max_concurrency > 1`, the level's summarization runs as ONE batch instead of a serial loop:

1. **Pre-create all parent nodes in community order** — placeholder text, mean birth own_embedding (members' mean, ADR-0014 §4), arena ids assigned in exactly the order the serial path would assign them. The per-parent O(N) `next_free_id` linear probe is gone entirely — the batch pre-creates parents with ids known up front (the community list is fixed for the level), and `Tree::add_node` now hands out the next id from a monotonic counter and returns it.
2. **One job per parent**: each job runs `summarize_draft` (read-only) + `commit_summarize` with `SummarizeDpScope::Subtree` — the DP recompute covers only the parent's own subtree, not the whole tree.
3. **`tree.set_root(last parent)` after the batch joins** — the same root state the serial path leaves behind (its last summarize ends with the last parent as root).

All other paths remain byte-identical serial: ≤ 1 community (that node IS the root), 2–7 communities (the NEW summarizing root), the degenerate guard (final root over ALL current nodes), and the 1-leaf case (no LLM call at all).

### 3. Determinism argument — parallel builds are tree-identical to serial builds

The communities of a level partition the current vertex set, so each parent's subtree is disjoint from every other parent's subtree. Consequently:

- **Drafts read only their own subtree** (children summaries + ε-gated anchors, ADR-0012 §1 — all inside that parent's subtree);
- **Commits write only their own arena slot** (own text + own_embedding) **and their own subtree's fidelity/loss**;
- **No `add_node` happens during a batch** — the arena's shape is frozen for the level, so arena ids never race;
- **The serial whole-tree-from-root DP at parent i visits exactly parent i's subtree**: the arena is a FOREST during the build (ADR-0014 §5) and earlier parents are unreachable orphans by the time parent i is root, so the per-parent Subtree DP is bit-identical to what the serial path computed over the same nodes.

Temperature-0 LLM + identical prompts → identical summaries regardless of call order (ADR-0012 §3). Therefore parallel builds produce the same tree as serial builds: same arena ids, same texts, same embeddings, same fidelity/loss values.

### 4. Failure semantics — fail-late on the batch, fail-fast stays serial

The batch is **fail-late**: when a job throws, the batch drains (every started job runs to completion), then the exception of the LOWEST job index is rethrown preserving its original type and message. Nothing is persisted on failure — `save_tree` only runs after the level loop completes (ADR-0014 §1), so a partial batch never reaches the store. The serial path (max_concurrency = 1 or any non-batched path) keeps its fail-fast behavior: it stops at the first failing community.

### 5. Thread-safety contracts (new, pinned by tests)

- `TargetLLM::complete` is **concurrently callable** — the abstract contract now promises thread-safe calls (ADR-0011's construct-once-per-pass lifecycle is unchanged).
- `OpenAiCompatibleLlm` uses a **thread_local curl context**: per-thread libcurl handle + response body, destructor-only cleanup at thread exit, per-call option rebinding, and the unchanged bounded retry policy (ADR-0011 §3). The client remains construct-once; the per-thread state makes that instance safe to share across batch workers.
- `StubLlm` / `CountingLlm` call counters are `std::atomic`, so `llm_calls` accounting stays exact under concurrency.
- The `Embedder` (OnnxEmbedder `Session::Run` + immutable `WordPieceTokenizer`, ADR-0008) is documented and tested thread-safe.

### 6. Execution primitives

- **`libs/maintain` ThreadPool**: fixed-capacity worker pool (max_workers), lazily spawned per batch and reused across ALL levels of a `build_tree` call; jobs claimed under mutex with a per-batch epoch (a leftover worker can never consume the next batch's cursor); run_batch drains fully and rethrows the lowest-index exception; an internal stop flag skips queued-but-not-started jobs after the first throw. Single-submitter contract: exactly one build thread submits batches.
- **`summarize_draft` / `commit_summarize` split in `libs/maintain`** (summarize_subtree.hpp): the draft phase is READ-ONLY over the tree (all guards, prompt assembly, ≤ 2 LLM calls, E4 hard truncation, final-draft embedding); the commit writes text + own_embedding and recomputes fidelity/loss over `SummarizeDpScope::{WholeTree, Subtree}`.
- **`compute_subtree_fidelity_loss` wrapper in `libs/core`** (fidelity.hpp) over the existing `dp_walk` — the Subtree-scope DP shares the one canonical recurrence (ADR-0009 §2's "exactly one copy" rule) with the whole-tree pass.

## Consequences

1. Build wall-clock drops toward **max(LLM latency, clustering time)** for HTTP-bound providers — the T2 bottleneck collapses to the first LLM round-trip of the batch instead of the sum of ~15003 of them.
2. Memory footprint is unchanged: no extra copies of tree state (drafts and commits touch disjoint arena slots; the concurrency cap is bounded at 256 in-flight).
3. `llm_calls` accounting stays exact — atomic counters, so the benchmark's llm_calls column remains a true per-build count under concurrency.
4. Call ORDER becomes nondeterministic, but content is not: summaries are identical to the serial path's at temperature 0, so runs remain reproducible in tree shape and content.
5. Maintenance sweep concurrency is explicitly OUT of scope — its step-dependent DP and structural mutations (ADR-0009 §2) keep it serial; parallelizing it is future work.
