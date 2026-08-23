#pragma once

#include <cstddef>
#include <functional>
#include <optional>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/mcp/mcp_server.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::app {

// The ONE testable seam for the v0 MCP tool surface (slice B4; ADR-0007: apps are
// the only wiring points). Registers exactly the five locked v0 tools on `server`,
// in this order:
//
//   * retrieve(prompt, budget?) -> context
//     Embeds the prompt once, walks the tree to a budget-bounded cut, and returns
//     the assembled context text. `budget` is the Context Budget in TOKENS: it
//     bounds how much context is returned — the most relevant nodes are selected
//     within the budget, so a smaller budget yields a more selective (smaller)
//     context. `budget` is optional; an absent budget uses `default_budget` (the
//     server's --default-budget). Dispatch-layer validation (schema type/required
//     checks) is owned by McpServer; this handler performs the semantic checks
//     ONLY: an empty prompt is an isError tool result, and an explicit budget < 1
//     is rejected at the boundary (converted to std::size_t only after the >= 1
//     guard — explicit casts satisfy -Wconversion -Wsign-conversion).
//     core::retrieve / core::assemble_context exceptions propagate to the
//     dispatch layer's documented allowlist (invalid_argument, runtime_error,
//     logic_error -> isError; assemble_context's corrupt-cut std::logic_error
//     included).
//
//   * trigger_maintain() -> summary
//     Runs maintain::trigger_maintain (baseline refresh, then one maintenance
//     pass) against `tree`/`embedder`/`store`, then RELOADS the freshly-persisted
//     baselines from the store into `calib` so subsequent retrieves use the
//     refreshed medians. Requires the Target LLM: `llm` is the abstract
//     maintain::TargetLLM (never the concrete OpenAiCompatibleLlm — the seam stays
//     interface-typed); when the optional is disengaged the tool returns an isError
//     result ("TargetLLM not configured — start server with --llm-base-url") so
//     the server still boots and serves retrieve without any LLM config.
//
//   * insert(assertion) -> inserted summary
//     Deterministic, no-LLM leaf insertion (maintain::insert_leaf; persists
//     inside). The handler owns the boundary rejects as isError results: a blank
//     assertion, and a tree whose root is a leaf (the single-leaf build shape —
//     insert_leaf would otherwise throw a raw logic_error at the descent).
//     Reports the new leaf's id and the affected ancestor chain.
//
//   * build(assertions) -> build summary
//     Full deterministic initial build (maintain::build_tree; LLM required for
//     summarization). Guards, IN ORDER, each an isError result: (1) no Target LLM
//     — the pinned kTargetLlmNotConfigured message, uniform for every call (the
//     1-assertion shape build_tree could serve without the LLM is closed by guard
//     (4), not this gate); (2) a non-empty tree — build only replaces an empty
//     store; (3) an empty `assertions` array (the schema's minItems: 1 is
//     advisory; the handler owns the boundary reject); (4) fewer than 2 assertions
//     — the 1-assertion build shape is a dead end: a leaf root that insert cannot
//     grow and trigger_maintain never visits (its gate is metric-only), so it is
//     rejected regardless of the LLM; (5) any non-string element (nlohmann's
//     type_error is not in the dispatch allowlist and would escape as -32603);
//     (6) any blank element. BuildOptions ship defaults with summarize.epsilon =
//     alpha_1 * fidelity_baseline (ADR-0006 §2a) and max_concurrency from the
//     server config (0 = auto = up to 256 in-flight calls per level, 1 = serial,
//     >= 2 = explicit cap; ADR-0015 §1); on success the built arena replaces
//     `tree` via a plain value move (ids stable, so result.root stays valid;
//     build_tree builds a local arena, so on throw neither `tree` nor `store` is
//     touched).
//
//   * stats() -> structural + calibration summary
//     Read-only. Reports the arena's node/leaf/internal counts, root id, root
//     subtree_depth, root text (the birth root from insert_leaf carries an EMPTY
//     text — tolerated), max arity, and the store's calibration baselines
//     (load_calibration_baselines never throws: unsaved baselines read as the
//     (1.0, 1.0) defaults, reported gracefully).
//
// The handlers capture `tree`, `embedder`, `store`, `calib`, and `llm` by
// reference — all must outlive `server`.
//
// The maintenance pass runs under MaintainOptions{.epsilon = alpha_1 ·
// fidelity_baseline} (ADR-0006 §2a) plus the locked v0 knobs (k_anchor=3, α=0.5,
// λ_loss=λ_fid=2.0, resolution=1.0, min_component_size=5): the pass gates
// (the maintenance gate) run on the baselines trigger_maintain refreshes internally
// FIRST, while ε carries the in-memory calibration at handler entry (≤1 pass lag
// — see mcp_server_tools.cpp). build wires the same ε into
// SummarizeOptions.epsilon at its handler entry.
void register_default_tools(
    setr::mcp::McpServer &server, setr::core::Tree &tree, const setr::core::Embedder &embedder,
    setr::core::TreeStore &store,
    const std::optional<std::reference_wrapper<const setr::maintain::TargetLLM>> &llm,
    setr::core::Calibration &calib, std::size_t default_budget, float alpha_1 = 1.0F,
    std::size_t max_concurrency = 0);

// Registers the two dev-facing ADMIN tools — the SIXTH and SEVENTH tools,
// complementing the locked v0 five. Registration order is retrieve,
// trigger_maintain, insert, build, stats, reset, setr_switch (main.cpp calls
// register_dev_tools right after register_default_tools). Takes the CONCRETE
// store::SqliteTreeStore (not the core::TreeStore interface) because both tools
// drive the store's lifecycle: close(), file deletion/replacement, reopen().
//
//   * reset(archive_path?) -> reset summary
//     ADMIN surface — the client controls a filesystem write (the archive copy)
//     and the store's deletion. Closes the store, deletes the db file (sidecars
//     `-wal`/`-shm`/`-journal` FIRST, the db LAST), reopens a fresh empty store,
//     replaces the in-memory `tree` with an empty arena, and reloads the
//     calibration baselines from the fresh store (the (1.0, 1.0) defaults);
//     beta/tau are untouched. The handler owns ALL boundary rejects as isError
//     results:
//       - read-only store      -> "reset requires a read-write store" (a
//                                 read-only store stays read-only across
//                                 reopen, so it can never be reset)
//       - blank archive_path   -> usage error, mirroring the `--config ""`
//                                 strictness in main.cpp
//       - archive destination that is (canonically) the db or any of its
//         `-wal`/`-shm`/`-journal` siblings -> refused (no self-clobber)
//       - archive destination that already exists -> refused (no clobber)
//       - archiving a WAL-mode store -> "reset supports rollback-journal dbs"
//         (PRAGMA journal_mode check; archiving is only supported for
//         rollback-journal dbs)
//     Failure atomicity: the archive copy happens BEFORE any destructive step;
//     a copy failure returns an isError with NOTHING destroyed and the store
//     still open. Post-failure recovery: any real failure after close attempts
//     a reopen of whatever remains (the old db is deleted LAST, so a
//     mid-sequence failure leaves it intact and reopens it; the tree is NOT
//     cleared); if the reopen itself fails, the store stays closed and the
//     server MUST be restarted. On success the result reports the pre-reset
//     tallies (nodes/leaves/root) and the archive destination, or the pinned
//     "reset complete: tree was already empty" text when the store held no
//     nodes. Handler exceptions match the other five tools (runtime_error and
//     friends -> isError via the dispatch allowlist).
//
//   * setr_switch(source_path, archive_path?) -> switch summary
//     ADMIN surface — hot-switches the TRACKED database: it copies another setr
//     db file's state into the file the server currently tracks (existing tracked
//     data is lost; the server keeps tracking the same file path — it does NOT
//     start tracking a different file). The handler owns ALL boundary rejects as
//     isError results:
//       - read-only store      -> "setr_switch requires a read-write store" (a
//                                 read-only store stays read-only across reopen,
//                                 so it can never be switched)
//       - blank source_path    -> usage error, mirroring the `--config ""`
//                                 strictness in main.cpp
//       - source that is not a regular file -> "setr_switch: source_path is not
//                                 a regular file"
//       - source that is (canonically) the tracked db or any of its
//         `-wal`/`-shm`/`-journal` siblings -> refused (no self-clobber)
//       - archive_path that is (canonically) the source db -> refused (the
//         switch would clobber the very file it copies from)
//       - archive_path that fails the shared archive guards (blank, tracked-db
//         self-clobber, exists, WAL) -> the same pinned texts as reset, prefixed
//         with "setr_switch"
//       - a WAL-mode SOURCE -> "setr_switch supports rollback-journal source dbs"
//         (the source's `-wal` file would carry uncheckpointed pages)
//       - a source whose load_tree throws anything but the pinned empty-store
//         message -> "setr_switch: source is not a valid setr db: <what>"
//     Pre-flight: the source is opened read-only and its tree loaded BEFORE any
//     destructive step; an empty source is legal (the switch lands on an empty
//     tree). Failure atomicity: the archive copy and the source->temp copy both
//     happen before any destructive step; a copy failure returns an isError with
//     NOTHING destroyed and the store still open (a leftover `.switch-tmp` is
//     intentionally tolerated — overwrite_existing makes the next attempt
//     succeed). Post-failure recovery: after close(), the sidecars are removed
//     FIRST and the temp is renamed over the db LAST, so a mid-sequence failure
//     leaves the old db intact and reopens it (the tree is NOT replaced); if the
//     reopen itself fails, the store stays closed and the server MUST be
//     restarted. On success the in-memory `tree` is replaced by the pre-flight-
//     loaded source tree and the calibration baselines are reloaded from the
//     switched db (beta/tau untouched). Handler exceptions match the other tools
//     (runtime_error and friends -> isError via the dispatch allowlist).
void register_dev_tools(setr::mcp::McpServer &server, setr::core::Tree &tree,
                        setr::store::SqliteTreeStore &store, setr::core::Calibration &calib);

}  // namespace setr::app
