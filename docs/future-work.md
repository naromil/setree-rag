# TreeSE RAG — Future Work

Status of the v0 system: the core algorithm is implemented, tested (15/15 ctest targets), and documented (see `docs/algorithm.md`, `architecture.md`, and `docs/adr/0001..0014`). This document is the roadmap of everything known to remain, grouped by theme, with status markers and a suggested execution order.

**Status legend:** *planned-contract* — already specified in an ADR; only implementation remains. *open* — design decisions remain. *per-deployment* — deliberately outside the library.

## A. Calibration & empirical tuning

The biggest open item. Everything in the calibration pool (ADR-0006) ships at a defensible default or auto-adapts via the 30s baseline walk (`refresh_baselines`) — only the following need one empirical tuning run on a real knowledge base:

1. **τ, β, α₁ — the three empirical placeholders** (*open*). τ (capability threshold) and β (loss-vs-direction weight) shape the capability score; α₁ sets the offset-aware summarizer's fidelity floor ε = α₁·fidelity_baseline. All three are locked in structure, uncalibrated in value (ADR-0006 §1, §2).
2. **Maintenance-gate lambdas λ_l = λ_f = 2.0** (*open*). The `needs_maintenance` OR-gate (loss > λ_l·loss_baseline OR ‖fidelity‖ > λ_f·fidelity_baseline) uses unitless placeholder multipliers; same empirical pool as (1).
3. **Re-summarization threshold formula** (*open*). Threshold-triggered early re-summary (a ‖fidelity‖/loss breach scheduling re-summarization before the periodic pass) is designed at the mechanism level (ADR-0004 §3b) but the exact trigger formula was never pinned.

## B. Product surfaces promised in the topology

4. **MCP server — `libs/mcp` + `apps/mcp-server`** (**DONE — slice B4**). The v0 tool surface (`retrieve(prompt, budget) → context`, `trigger_maintain`, `insert`, `build`, `stats`) ships over a protocol-pure JSON-RPC 2.0 / stdio layer, wired by the app (ADR-0007 Decision 2 — the MCP deployment shape — anchors the tool surface; the ADR-0004 §3b amendment that gave `trigger_maintain` its MCP tool surface is the secondary anchor; ADR-0007 Decision 8 is the TargetLLM *interface*, not the tool surface). `expand_node` (manual directional descent, motivated by the structured tree-cut return) remains the deferred MCP v2 tool.
5. **Reference host wiring** (*planned-contract*). The seam "apps are the only places allowed to wire embedder + store + maintain together" exists, but no production app exercises it (the playground is a smoke demo). Includes the host-side scheduler for the 30s baseline walk / 5-minute maintenance pass — host-owned by design (ADR-0004, slice 4e amendment). The MCP `build`/`insert`/`stats` tools partially fulfill the host-side population role — a fresh store can be populated and inspected over the wire — while the host-side scheduler itself remains host-owned by design.
6. **Static config file loader** (**DONE — slice B6**). Startup calibration now loads from a strict JSON config file (`apps/mcp-server/config.{hpp,cpp}` — `load_config_file` + `apply_cli_overrides`): the static placeholders τ/β/α₁ plus the retrieve `default_budget`, with CLI > file > built-in defaults precedence (`--config`, env fallback `TREE_RAG_CONFIG`). The dynamic baselines (loss_baseline, fidelity_baseline) are fully implemented in the SQLite calibration table via `refresh_baselines`. Forward-compat note: the schema is STRICT — the B5 additions are EXACTLY THREE KEYS (T_periods, resolution, min_comm_size) and are still rejected as unknown keys by the strict loader until slice B5 lands, then the key set extends. `k_neighbors` is a lib-internal HNSW knob (ADR-0006 §4) and `arity_cap` is ship-locked at 7 (ADR-0004 §2b) — neither is a B5 config addition.
7. **Host-injection adapter** (*per-deployment*). Vendor-coupled glue for real AI chats; deliberately outside the library.

## C. Scale-up paths (documented contracts, not built)

8. **HNSW** (*planned-contract*). Exact kNN is the v0 choice; HNSW is the recorded scale-up path with knobs already specified (M=16, ef_construction=200, ef_search=50, k=32 — ADR-0006 §4 and the slice-4f amendment). The trigger is now a measured rule evaluated per rung by the E15 harness (docs/benchmarks.md): build wall-time > `--build-budget` (600 s default), or t(n) ≥ 3.5 × t(n/2) for consecutive doublings when both n/2 and n/4 are on the ladder (evaluable at n=2000 and n=50000 on the default ladder), or peak RSS > `--mem-budget` (12 GiB default). The app reports the largest unflagged rung as the exact-kNN ceiling; a flagged rung means HNSW is mandatory from that size on. **Measured trigger (2026-08-09, rungs 100–25000, and 2026-08-10, rung 50000 — this machine, docs/benchmarks.md): the build-budget clause fired at n=25000 (1121.4 s) and n=50000 (3212.0 s) vs the 600 s budget — HNSW is now justified from n=25000 on this machine, with the exact-kNN ceiling at n=12500.** The superlinear clause (max ratio 2.61 < 3.5) and the RSS clause (10.04 GB < 12 GiB) have not fired.
9. **Embedder L2 / L3** (*planned-contract*, ADR-0007 Decision 4). Local-service and cloud-API embedder implementations behind the `Embedder` interface (L1 in-process ONNX is the only one built). Swapping the embedding model itself (bge/gte/e5) is interface-supported.
10. **TargetLLM streaming + cloud adapters** (*open*). Streaming was deferred without contract changes (ADR-0011); any cloud-specific adapter work beyond the generic OpenAI-compatible client.
11. **Full-rebuild repair path** (*open*). Deep persistent mess is documented as a full-rebuild candidate (ADR-0005 §4 amendment), but no incremental "rebuild this subtree from scratch" entry point exists yet.

## D. Capability-predictor upgrades (v1+ slots, explicitly abandoned for v0)

12. **RUMS-style distillation** (*open*, v1 slot). An offline-learned utility predictor replacing or augmenting the geometric capability score. ADR-0002 §4 documents the ~0.39 Pearson ceiling and why v0 skipped distillation entirely.
13. **Graph-based distance** (*open*, v1 slot). ConceptNet/Wikipedia distance as a classifier feature — rejected for v0 (user-specific KB content is invisible to public graphs), may return as a v1 feature.

## E. Verification & housekeeping

14. **End-to-end latency proof** (**DONE — slice E15**). The benchmark harness (`apps/benchmark`, `tree-rag-benchmark`) measures `query_total` P50/P99 per rung over held-out queries with the ONNX embedder — the E14 verdict (PASS iff P50 ≤ 100ms AND P99 ≤ 1000ms) turns the analytic budget (ADR-0005 §5) into a measured one. **Measured (2026-08-09, rungs 100–25000, and 2026-08-10, rung 50000 — full Release ladder on `eng_news_2025_100K`): E14 PASS 9/9 — worst query_total P99 is 21.6 ms @ n=10000 vs the 1000 ms budget; P50 stays 5.6–10.5 ms across all rungs (docs/benchmarks.md).**
15. **Real-corpus build benchmarking** (**DONE — slice E15**). The harness runs the per-size ladder (cumulative prefixes, 100 → 50,000 on the default ladder) over a fetched Leipzig corpus and records per-rung embed/build/total times, peak RSS, and the HNSW-mandatory decision (8). Exact kNN's O(n²·d) cost is now measured, not assumed. **Measured (2026-08-09, rungs 100–25000, and 2026-08-10, rung 50000 — this machine): the ladder ran 100 → 50,000 (build 0.99 s → 3212.0 s, peak RSS 10.04 GB @ 50k) and the HNSW-mandatory decision fired — exact-kNN ceiling 12,500, HNSW-mandatory from 25,000 (docs/benchmarks.md).**
16. **CI model-asset story** (*open*). `model.onnx` (~90MB) is fetch-only via `scripts/fetch_all_minilm_l6_v2.sh`; CI and other machines need the fetch step or a cache.
17. **Push** (*housekeeping*). The branch sits ahead of `origin/main` (1 commit at the time of writing — `278aee8`), still unpushed — the user's call.

## Suggested order

1. **MCP server (B4)** — **done** (slice B4); `expand_node` remains MCP v2.
2. **Static config loader (B6)** — **done** (slice B6): strict JSON config (`--config` / `TREE_RAG_CONFIG`, CLI > file > defaults), α₁ wired into the trigger_maintain ε gate (ε = α₁ · fidelity_baseline); B5's T_periods/resolution/min_comm_size keys land with slice B5.
3. **Real-corpus benchmark (E15)** — **done** (slice E15): the harness landed and the full-ladder run completed (Phase 5.2, 2026-08-09 rungs 100–25000 and 2026-08-10 rung 50000 — docs/benchmarks.md); calibration is the next step.
4. **Empirical calibration (A1 + A2)** — τ, β, α₁, λ_l, λ_f — the calibration pass can now use the E15 `bench-out/` artifacts (per-rung results.csv + the HNSW decision) instead of needing a fresh knowledge base.
5. **HNSW (C8)** — the benchmark has now flagged rungs under the harness's measured rule (25000 and 50000 — item 8, docs/benchmarks.md).
6. Everything else as context demands.
