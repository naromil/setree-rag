#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "maintenance_state.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::app {

// The engine's tool-result surface: one op returns the tool text, the isError
// flag and a structured payload exactly like the old MCP tool handlers did (the
// TS layer renders isError results and turns handler throws into the protocol's
// allowlist). `payload` is always present on the wire; an op with nothing
// structured to report leaves it an empty object.
struct EngineOpResult {
    std::string text;
    bool is_error{false};
    nlohmann::json payload{nlohmann::json::object()};
};

// The knobs one maintenance run needs (the maintenance slice of ServerConfig).
// ε is absolute (no baseline scaling), the threshold gates re-summarization, and
// resolution/k_neighbors wire into both the build and the pass. max_concurrency
// bounds in-flight LLM calls (0 = auto, 1 = serial).
struct MaintenanceKnobs {
    float epsilon{1.0F};
    int faithfulness_threshold{60};
    float resolution{1.0F};
    std::size_t k_neighbors{32};
    std::size_t max_concurrency{0};
};

using LLMRef = std::reference_wrapper<const setr::maintain::TargetLLM>;

// The engine ops — one free function per tool of the former apps/mcp-server
// surface, namespace setr::app. Each parameter list is the handler's
// closure-capture set from the registration seam; `arguments` is the tool-call
// `arguments` JSON object, already shape/type-validated by the TS tool layer
// (the ops perform the SEMANTIC checks ONLY — empty prompt, budget < 1, blank
// assertion, the build guard order, the reset/switch boundary rejects — and read
// keys exactly as the MCP handlers did).
//
// Two kinds of op, and the split is the contract:
//   * INTERACTION ops (retrieve, stats, insert, build, reset, trigger_maintain,
//     setr_switch) answer from the published snapshot, push onto the mutation
//     queue, or check guards. Every one of them is short and takes no lock that
//     the pass holds for its duration; none of them can be stalled by a pass.
//   * ONE PASS op (maintenance_run): applies the queued mutations, optionally
//     runs the maintenance pass, persists and republishes the snapshot. It holds
//     the writer-only `mutation_mutex` for its whole duration and is the only
//     op that writes the tree.
//
// Ownership contract: `tree`, `embedder`, `store`, `calib`, `mutation_mutex`,
// `maint` and `snapshot` must outlive every call. `snapshot` is the
// published-tree atomic (shared_ptr to a CONST Tree) the reader ops serve
// lock-free and the writing ops republish. `mutation_mutex` is the WRITER-ONLY
// lock: only maintenance_run holds it for a whole run; setr_switch takes it with
// try_lock (never waits); readers never take it at all.
//
// CALLER CONTRACT — two threads, fixed division (engine_api.hpp): the
// interaction thread drives the interaction ops (reads, enqueues, guards,
// switch) and never blocks on the pass; the pass thread drives maintenance_run
// only, at most one at a time. A third caller would have to respect the same
// division — the writer-only mutex is what serializes writers, and there is no
// blanket "one caller" rule anymore.

// retrieve(prompt, budget?) -> context. Serves the published snapshot
// unconditionally: a reader loads one atomic shared_ptr and never takes a lock,
// so retrieval is never queued behind pass work. `budget` is the Context Budget
// in TOKENS; absent -> `default_budget`. core::retrieve/core::assemble_context
// exceptions propagate to the caller (invalid_argument/runtime_error/logic_error
// map to isError results engine-side).
EngineOpResult op_retrieve(const setr::core::Embedder &embedder,
                           const setr::core::Calibration &calib, std::size_t default_budget,
                           const std::atomic<std::shared_ptr<const setr::core::Tree>> &snapshot,
                           const nlohmann::json &arguments);

// trigger_maintain() -> ack. Requires the Target LLM: when `llm` is disengaged
// the op returns the pinned kTargetLlmNotConfigured isError result; otherwise it
// records ONE pending maintenance request ("maintenance requested") that the
// next maintenance_run serves. The request is a flag, not a queue entry, so a
// burst of calls coalesces into one pass; a request that arrives while a run is
// in flight is served by that run's successor rather than lost (the run
// exchanges the flag at its top).
EngineOpResult op_trigger_maintain(MaintenanceState &state, const std::optional<LLMRef> &llm,
                                   const nlohmann::json &arguments);

// insert(assertion) -> ack. Blank assertion -> isError. Otherwise the insertion
// is enqueued under the queue mutex only ("insert queued", O(1), never waits for
// a pass) and applied by the next maintenance_run. A legacy leaf-root tree is
// wrapped into an internal frame at apply time (ADR-0024), so there is no
// refusal to pre-check.
EngineOpResult op_insert(MaintenanceState &state, const nlohmann::json &arguments);

// build(assertions) -> ack. Guards, IN ORDER, each an isError result: (1) no
// Target LLM; (2) a non-empty published snapshot; (3) an empty `assertions`
// array; (4) fewer than 2 assertions; (5) any non-string element; (6) any blank
// element. On success the build is enqueued ("build queued") and applied by the
// next maintenance_run, which re-checks the LLM and the empty-tree precondition
// against the live tree at apply time.
EngineOpResult op_build(MaintenanceState &state,
                        const std::atomic<std::shared_ptr<const setr::core::Tree>> &snapshot,
                        const std::optional<LLMRef> &llm, const nlohmann::json &arguments);

// stats() -> structural summary. Read-only; serves the published snapshot.
EngineOpResult op_stats(const std::atomic<std::shared_ptr<const setr::core::Tree>> &snapshot,
                        const nlohmann::json &arguments);

// reset(archive_path?) -> ack. Performs ONLY the filesystem-safe
// archive-destination checks (blank, canonical self/sidecar, exists) and
// enqueues a ResetMutation ("reset queued"). The maintenance run applies the
// db-dependent guards (read-only store, WAL journal mode), the archive copy and
// the destructive sequence, while it owns the store connection — so those
// rejections surface as "maintenance: reset failed: …" lines in the run's
// payload.failures rather than as op-level isError results.
EngineOpResult op_reset(MaintenanceState &state, setr::store::SqliteTreeStore &store,
                        const nlohmann::json &arguments);

// setr_switch(source_path, archive_path?) -> switch summary. ADMIN surface:
// hot-switches the tracked database. Takes the writer-only mutation_mutex with
// try_lock and requires a drained queue — a held lock or a non-empty queue is
// the pinned "setr_switch: worker busy, retry later" isError, never a wait; on
// success it copies the source over the tracked db, adopts the loaded tree,
// reloads the oracle (OracleIdSpace::LoadedTree) and republishes the snapshot so
// lock-free readers see the switched tree immediately. Owns ALL boundary rejects
// as isError results (read-only store, blank/non-regular source, canonical
// self/sidecar source, archive-vs-source self-clobber, the shared archive guards
// prefixed "setr_switch", a WAL-mode source, an invalid source db).
EngineOpResult op_setr_switch(setr::core::Tree &tree, setr::store::SqliteTreeStore &store,
                              std::mutex &mutation_mutex, MaintenanceState &state,
                              std::atomic<std::shared_ptr<const setr::core::Tree>> &snapshot,
                              const nlohmann::json &arguments);

// maintenance_run() -> run report. THE pass op: takes the writer-only
// mutation_mutex for the whole run, pops the queue (FIFO) and applies every
// mutation with per-mutation isolation (a failure is one line on the failures
// channel, the tree keeps that mutation's partial state, the store is reopened
// where the reset body reopens it), then runs the maintenance pass when the gate
// fires (`llm engaged && (an insert applied || a build applied || maintain
// requested)`) and republishes the snapshot iff the tree mutated.
//
// The result: `text` is the pass summary when a pass ran, else ""; `payload` is
// {applied: {insert, build, reset}, mutated, maintain, messages: [...],
// failures: [...], pass: {levels_rebuilt, parents_created, wrappers_created,
// empty_nodes, reused_nodes, nodes_re_summarized, errors}}.
//
// `messages` and `failures` are the SAME line texts as the deleted worker's
// stderr lines split into two channels, because the host renders them with
// different severity: `messages` carries what the run DID ("inserted: id=…",
// "build complete: …", "reset complete: …") and `failures` carries what the run
// could not do ("maintenance: insert/reset/build failed: …", "maintenance pass
// failed: …"). One array forced the host either to warn on successes or to print
// failures as ordinary progress, so the split is the contract, not a formatting
// choice. `arguments` is ignored.
EngineOpResult op_maintenance_run(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                                  setr::store::SqliteTreeStore &store,
                                  const setr::core::Calibration &calib, std::mutex &mutation_mutex,
                                  MaintenanceState &state,
                                  std::atomic<std::shared_ptr<const setr::core::Tree>> &snapshot,
                                  const std::optional<LLMRef> &llm, const MaintenanceKnobs &knobs,
                                  const nlohmann::json &arguments);

}  // namespace setr::app
