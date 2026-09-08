# Selective Expansion Tree (SETree)

A retrieval algorithm for LLMs that organizes a user's knowledge base into a hierarchical summary tree and, at query time, produces a coherent context by selecting a **tree cover** through that tree: greedily expanding, from a global best-first heap, the child whose parent is least capable in the direction the prompt cares about, until the context budget is reached.

The goal is an **overall view of the user while not disregarding details**: a prompt about a niche corner of the knowledge base resolves to the specific facts it needs — nothing is silently dropped, and nothing generic is padded in.

## How it works

- **Index time:** leaf facts (atomic assertions) are embedded and clustered bottom-up over their leaf-centroids (exact kNN + Leiden), with all summaries generated in a single deferred pass, into a hierarchy of summaries. Every internal node carries its **fidelity** — an embedding-vector measure of how far its summary drifts from its subtree leaves — plus a scalar **loss**. A parent summary's token size is constrained to be no larger than its children's total, making the hierarchy budget-monotone.
- **Query time:** the prompt is embedded once and the tree is walked greedily from a single global best-first heap. Each step pops the child with the highest per-child **capability score** (the direction in which its parent is least capable) and selects it. The result is a **tree cover** — every leaf covered at least once, with carried nodes (all their children selected) hidden from output — assembled within a per-call token budget. Query path: P50 ≤ 100ms, hard cap 1000ms; the target LLM is never called at query time.
- **Maintenance time:** maintenance is event-driven and strictly per-mutation. An **in-process worker thread** (the sole writer to the tree) runs a drain loop: each pass runs a two-phase incremental rebuild — a level-0 clean skip by exact member-id comparison against the persisted oracle; otherwise a per-level dirty loop (a level is dirty iff its member set changed or any member's clustering centroid differs component-wise by exact `!=`), G1-patching the kNN graph at every dirty level, rerunning `natural_subcluster` per affected community with parent preservation (an unchanged community keeps its old parent node — zero LLM work), and stopping early at the first clean level; an empty or unusable oracle delegates to the full `cluster_hierarchy` rebuild. The fidelity DP runs inside the rebuild and `subtree_depth` is set at parent creation. The oracle is persisted atomically as `PerLevelHierarchyState` (per-level `member_ids`/`member_centroids`/`parent_ids`/`leiden_assignment` + kNN adjacency) alongside the tree via `save_tree_with_hierarchy` — then a whole-tree faithfulness re-summarization (faithfulness < threshold or unknown, default 60). Baselines (`loss_baseline`/`fidelity_baseline`/`refresh_baselines`/`save_calibration_baselines`) are retired by ADR-0023; capability is `β·per_level_loss` raw (see ADR-0023).

## Quickstart

### Dependencies

- CMake ≥ 3.20, a C++20 compiler
- [ONNX Runtime](https://onnxruntime.ai) (CPU build is fine), SQLite 3, libcurl, nlohmann-json — on Arch: `pacman -S onnxruntime-cpu sqlite curl nlohmann-json`

### Build and test

```sh
# fetch the embedding model asset (~90MB, not committed)
./scripts/fetch_all_minilm_l6_v2.sh

cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build          # 21 targets; the ONNX and benchmark smokes skip (exit 77) if the model is absent
./build/apps/playground/setr-playground
```

### Benchmark quickstart

```sh
# fetch the benchmark corpus (Leipzig eng_news_2025_100K, ~11.4 MB — not committed)
./scripts/fetch_benchmark_corpus.sh

# benchmarks are timing measurements — build Release; Debug builds distort timings
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release

# the default run: full ladder 100 → 50,000 sentences, results into bench-out/
./build-release/apps/benchmark/setr-benchmark
```

The run prints a per-rung table plus the HNSW-mandatory decision line and writes `bench-out/results.csv` (one row per rung) next to one `tree_<n>.db` per size. Debug builds distort timings (sanitizers, no optimization) — measure on Release only. See [docs/benchmarks.md](docs/benchmarks.md) for the full reference.

### MCP server quickstart

```sh
# Serve the five v0 MCP tools over JSON-RPC 2.0 / stdio (plus the dev-facing admin tools `reset` and `setr_switch`).
# build (like trigger_maintain) requires the Target LLM — pass --llm-base-url:
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"build","arguments":{"assertions":["the user works on SETree","the user writes C++20"]}}}' \
  '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"stats"}}' \
  '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"what does the user work on?","budget":512}}}' \
  '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"insert","arguments":{"assertion":"the user reads Hacker News"}}}' \
  | ./build/apps/mcp-server/setr-mcp-server --db kb.db --llm-base-url http://localhost:8080/v1
```

Note: `kb.db` need not hold a pre-existing tree — a fresh database is populated via the `build` tool (which requires at least 2 assertions; a single-assertion `build` is refused, since such a tree could never grow) or via the first `insert`, which creates an internal root — further `insert` calls succeed. Until it holds a tree, `retrieve` returns an empty context.

`--llm-base-url` must point at a live OpenAI-compatible chat-completions endpoint (e.g. llama-server, Ollama, vLLM, or a tiny local stub) — otherwise `build` (and `trigger_maintain`) return an `isError` tool result.

**Async modifications:** `insert`, `build`, and `trigger_maintain` are **asynchronous** — they enqueue work to the in-process maintenance worker and return an **ack** immediately ("insert queued" / "build queued" / "maintenance requested") rather than a synchronous result. The worker applies the queued mutations (sole writer) and runs a maintenance pass after draining. `retrieve` and `stats` remain synchronous.

### Server config file (optional)

Startup calibration comes from a JSON config file, the CLI, or built-in defaults — in that order of precedence (CLI wins):

```json
{
  "calibration": { "beta": 1.0, "tau": 0.5, "epsilon": 1.0, "faithfulness_threshold": 60 },
  "default_budget": 4096,
  "max_concurrency": 0,
  "context_window": 8192
}
```
- Every key is optional; the schema is **strict** — an unknown key anywhere (top level or inside `calibration`) fails the boot, naming the key. A typo must not silently degrade every request. See `apps/mcp-server/config.hpp:16` for canonical defaults.
- `--config <path>` selects the file; without it the server falls back to the `SETR_CONFIG` env var. An **empty** env value counts as "not given"; `--config ""` is a usage error.
- `beta`/`tau`/`epsilon`/`faithfulness_threshold` must be finite; `epsilon >= 0`, `faithfulness_threshold` is an int in [-100,100] default 60; `default_budget` ≥ 1. `epsilon` is absolute per-child fidelity floor (no baseline scaling); `faithfulness_threshold` is the bottom-up re-summarization gate. Capability is `β·per_level_loss` raw (no `loss_baseline` normalization — ADR-0023).
- The dynamic baseline is **retired by ADR-0023** — the store no longer has a calibration table; `PerLevelHierarchyState` (per-Clustering-Level HIT-oracle state — per-level `member_ids`/`member_centroids`/`parent_ids`/`leiden_assignment` + kNN adjacency) is persisted atomically with `save_tree_with_hierarchy` as the HIT oracle. Historical `loss_baseline` (median per-level loss) and `save_calibration_baselines`/`refresh_baselines` are retired.
- `--beta` / `--tau` / `--default-budget` override the file; the file overrides the built-in defaults.

## Repository layout

```text
apps/playground/     demo executable
apps/mcp-server/     stdio MCP server: wires the v0 tools (retrieve, trigger_maintain, insert, build, stats) to the concrete stack; dev-facing admin tools `reset` and `setr_switch` register together via the combined `register_dev_tools` seam outside the locked v0 surface
apps/benchmark/      benchmark harness: corpus reader + scaling ladder + latency proof (stub LLM by default, optional --llm-base-url)
apps/inspect/        read-only DB inspector (Bun + TypeScript): dumps tree shape, per-node properties, faithfulness, health diagnostics; `host` mode serves the same data as a web UI (never writes); optional AI chat mode drives a spawned setr-mcp-server (ADR-0025 — the chat itself can mutate the DB)
libs/core/           dependency-free core: domain types, interfaces, capability, tree cover, query surface
libs/embed/          all-MiniLM-L6-v2 embedder (ONNX Runtime, hand-rolled WordPiece tokenizer)
libs/store/          SQLite TreeStore (schema, serialization, PerLevelHierarchyState per-level persistence)
libs/maintain/       offline: insert_leaf, summarizer, incremental rebuild (incremental_rebuild/cluster_hierarchy with HIT oracle + G1 patching), maintenance passes, Leiden, build_tree
libs/mcp/            protocol-pure MCP layer: JSON-RPC 2.0 over stdio, tools injected as handlers
docs/adr/            decision records 0001–0025
architecture.md      module topology, contracts, data flow
CONTEXT.md           glossary (canonical terminology)
scripts/             asset fetch script
tests/               zero-dependency test harnesses per target
```

The inspector runs via Bun from `apps/inspect/` (no CMake target): `bun run src/index.ts --db <path> ...` for the CLI and `bun run src/serve.ts --db <path> [host]` for the interactive web UI — Overview, Tree, Node, Flat, Top, and JSON tabs over the same read-only inspection data — on a loopback-only HTTP server (default port 8123; `--port <n>` and `--no-open` adjust it). Reload re-reads the DB into a fresh snapshot; the DB is never written. An optional AI chat (`--chat <config.json>`, or interactive setup when no config exists; env fallback `SETR_INSPECT_CONFIG`) adds a CLI REPL and a Chat tab in the web UI that drive a spawned setr-mcp-server — chat history stays in memory, manual tool runs are visible to the agent, and the chat itself can mutate the DB (ADR-0025).

## Documentation

- **CONTEXT.md** — canonical glossary (Tree Cover, Carried, Capability Score, Fidelity, Loss, Context Budget, Offset-Aware Summarization, …).
- **architecture.md** — module topology, contracts, data flow, latency budget.
- **docs/adr/0001–0025** — the decision records (fidelity formulation, capability approach, leaf granularity, maintenance model, calibration, module structure, embedder stack, node model, persistence, client contract, summarizer delivery, Leiden contract, build orchestration, concurrent summarization, web inspect host, hard arity cap removal, centroid-based clustering + deferred summarization, singleton carry-forward, event-driven component-rebuild maintenance, constrained full-dissolution rebuild, incremental HIT-oracle rebuild, inspect chat mode).
## Acknowledgements

- **HIT-Leiden** — the maintenance path (per-level dirty tracking against a persisted hierarchy oracle, G1 kNN graph patching, affected-community recomputation) follows the algorithm of Chunxu Lin, Yumao Xie, Yixiang Fang, Yongmin Hu, Yingqian Hu, and Cheng Chen, *Maintaining Leiden Communities in Large Dynamic Graphs* ([arXiv:2601.08554](https://arxiv.org/abs/2601.08554), 2026). See [ADR-0023](docs/adr/0023-incremental-hit-oracle-rebuild.md) for how it maps onto this repo.
- **[hit-leiden](https://github.com/randomvariable/hit-leiden)** (MIT OR Apache-2.0) — the persisted `PerLevelHierarchyState` oracle is modeled on its `CommunityState` (`partition_state` + `hierarchy_levels` + per-level kNN adjacency for G1 patching). License texts in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Status

v0 core complete: build, insert, maintain, retrieve, persistence, embedder, tests, and the stdio MCP server (v0 tools `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`; dev-facing admin tools `reset` and `setr_switch` outside the locked v0 surface). Four calibration placeholders (τ, β, epsilon, faithfulness_threshold) await an empirical tuning pass on a real knowledge base. The HNSW scale-up (documented contract) remains the planned next step.
