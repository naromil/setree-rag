# ADR-0015: Concurrent Summarization — Parallel Per-Level LLM Batches in build_tree

**Status:** Accepted
**Date:** 2026-08-11
**Source:** Phase 3 concurrency slice (thread_pool.hpp: "Phase 2 concurrency slice; Phase 3 runs per-community LLM summarization jobs through it") — benchmark evidence (docs/benchmarks.md full-ladder run) + implementation records
**Resolves:** ADR-0014 Consequence 3's open build-cost question (build time dominated by one LLM summarize per internal node) — the benchmark's build-budget trip at rungs 25000/50000.
**Amended by:** ADR-0019 (Decision 2 / Decision 3 — the parallel batch is a global post-build pass over pre-created parents)

## Context

The Phase 5.2 full-ladder benchmark (docs/benchmarks.md, Release, deterministic `StubLlm`) quantifies where build time goes: at n = 50000 leaves, `build_tree` takes **3211.99 s** for 15003 internal nodes — i.e. ~15003 serial LLM summarize calls (ADR-0014 §4), one round-trip after another. The build is dominated by serial LLM round-trips: this is bottleneck T2, and it is exactly the term the build-budget clause trips on (build_s > 600 s at both 25000 and 50000). Exact-kNN/Leiden/clustering time is fixed regardless of LLM concurrency — only the summarization loop can be parallelized.

Two facts make concurrency safe. First, summarize calls run at temperature 0.0 (ADR-0012 §3), so identical prompts produce identical drafts no matter when or on which thread they run. Second, the user decided to parallelize the BUILD PATH ONLY: the maintenance sweep stays serial, because it is step-dependent — a whole-tree fidelity DP after each step (ADR-0009 §2), a shared flagged set, and structural mutations at every step.

The user chose the default "try as many as possible": each in-flight summarize is HTTP-bound work needing ~1 CPU core, so the practical ceiling is a configurable in-flight cap, not machine cores. Encoding: **default 0 = auto = 256 in-flight; 1 = serial (the determinism oracle); ≥ 2 = explicit cap.**

## Decisions

### 1. `BuildOptions.max_concurrency` (size_t, default 0)

A new build knob with three regimes: `0` = auto = at most 256 LLM calls in flight; `1` = serial (byte-identical to the pre-concurrency path — the determinism oracle for tests and diffing); `≥ 2` = explicit in-flight cap. Validation lives with the other BuildOptions guards (fail-fast before any mutation or LLM call, ADR-0014 §1): `max_concurrency` is a count and accepts any value including 0; no new validation is needed beyond the existing option preflight.

### 2. Global level-by-level summarization pass (after the hierarchy is built) — ADR-0019

The parallel batch is a **global level-by-level pass AFTER the hierarchy is built** (ADR-0019), not a per-level batch interleaved with clustering. The LLM-free cluster loop (ADR-0019) pre-creates every parent (placeholder text, mean birth own_embedding, centroid returned — no summarization), then the deferred pass summarizes bottom-up over the recorded levels (depth `1` .. root):

1. **Parents are pre-created in the cluster loop** — `create_parent` assigns arena ids via the monotonic counter in community order (identical to the serial order); `Tree::add_node` hands out the next id and returns it. The `next_free_id` linear probe is gone. No `add_node` happens inside the summarization pass — only `commit_summarize` writes.
2. **One job per parent per level**: each job runs `summarize_draft` (read-only) + `commit_summarize` with `SummarizeDpScope::Subtree` — the DP recompute covers only that level's parent's own subtree.
3. **When a level has > 1 node and `max_concurrency > 1`**, the level's summarizes run as ONE batch on the ThreadPool; otherwise (single-node level, or `max_concurrency = 1`) the level runs serial. The final root is a single-element level and always summarizes serial.

All other paths remain byte-identical serial: ≤ 1 community (that node IS the root), the degenerate guard (final root over ALL current nodes) as a single-element level, and the 1-leaf case (no LLM call at all).

### 3. Determinism argument — parallel builds are tree-identical to serial builds

The communities of a level partition the current vertex set, so each parent's subtree is disjoint from every other parent's subtree. Consequently:

- **Drafts read only their own subtree** (children summaries + ε-gated anchors, ADR-0012 §1 — all inside that parent's subtree);
- **Commits write only their own arena slot** (own text + own_embedding) **and their own subtree's fidelity/loss**;
- **No `add_node` happens during the deferred pass** — all parents are pre-created in the LLM-free cluster loop (ADR-0019), so the arena's shape is frozen for the whole pass and arena ids never race;
- **The Subtree-scope DP at a parent visits exactly that parent's subtree**: each parent is the root of its own disjoint subtree, so the per-parent Subtree DP is bit-identical to what the serial path computed over the same nodes. The final root's Subtree-scope commit IS the whole-tree DP (it is the arena root), so its result equals `compute_fidelity_loss` exactly (fidelity.cpp:137-139).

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
- **`summarize_draft` / `commit_summarize` split in `libs/maintain`** (summarize_subtree.hpp): the draft phase is READ-ONLY over the tree (all guards, prompt assembly, ≤ 2 LLM calls, E4 hard truncation, final-draft embedding); the commit writes text + own_embedding and recomputes fidelity/loss over `SummarizeDpScope::{WholeTree, Subtree, Deferred}`. `Subtree` (this ADR's per-parent scope) recomputes only that parent's own subtree and is what `build_tree`'s per-parent commits use; `Deferred` recomputes NOTHING — the caller owns the refresh, and the whole-tree bottom-up pass (`re_summarize_faithfulness_pass`) uses it for its per-level commit loop, running ONE `compute_fidelity_loss` after each level's commits rather than one per committed node (`maintenance_pass.cpp:248-261`; the drafts of a level are produced before any of its commits, and nothing in the commit loop reads fidelity/loss, so the batch's post-level DP leaves exactly the values a DP-per-commit would have left at Θ(depth·N·d) instead of Θ(R·N·d)).
- **`compute_subtree_fidelity_loss` wrapper in `libs/core`** (fidelity.hpp) over the existing `dp_walk` — the Subtree-scope DP shares the one canonical recurrence (ADR-0009 §2's "exactly one copy" rule) with the whole-tree pass.

## Consequences

1. Build wall-clock drops toward **max(LLM latency, clustering time)** for HTTP-bound providers — the T2 bottleneck collapses to the first LLM round-trip of the batch instead of the sum of ~15003 of them.
2. Memory footprint is unchanged: no extra copies of tree state (drafts and commits touch disjoint arena slots; the concurrency cap is bounded at 256 in-flight).
3. `llm_calls` accounting stays exact — atomic counters, so the benchmark's llm_calls column remains a true per-build count under concurrency.
4. Call ORDER becomes nondeterministic, but content is not: summaries are identical to the serial path's at temperature 0, so runs remain reproducible in tree shape and content.
5. Maintenance sweep concurrency is explicitly OUT of scope — its step-dependent DP and structural mutations (ADR-0009 §2) keep it serial; parallelizing it is future work.
