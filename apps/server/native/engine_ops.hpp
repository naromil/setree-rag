#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::app {

// The in-process maintenance worker (host wiring). Forward-declared so the ops
// can take a pointer to it without pulling the worker's full definition into
// this header; the ops only enqueue / query it.
class MaintenanceWorker;

// The engine's tool-result surface: one op returns the tool text plus the
// isError flag exactly like the old MCP tool handlers did (the TS layer renders
// isError results and turns handler throws into the protocol's allowlist).
struct EngineOpResult {
    std::string text;
    bool is_error{false};
};

// The seven engine ops — one free function per tool of the former
// apps/mcp-server surface, namespace setr::app. Each parameter list is the
// handler's closure-capture set from the registration seam (worker-path vs
// synchronous-path duality preserved per op); `arguments` is the tool-call
// `arguments` JSON object, already shape/type-validated by the TS tool layer
// (the ops perform the SEMANTIC checks ONLY — empty prompt, budget < 1, blank
// assertion, the build guard order, the reset/switch boundary rejects — and
// read keys exactly as the MCP handlers did).
//
// The maintenance pass runs under MaintainOptions{.epsilon = epsilon, k_anchor
// = 3, faithfulness_threshold, resolution, k_neighbors} with ε/threshold/
// resolution/k_neighbors carrying the in-memory config at op entry; build wires
// the same ε/resolution/k_neighbors into BuildOptions (see engine_ops.cpp).
// resolution and k_neighbors are file-only (calibration.resolution/k_neighbors)
// and default to the MaintainOptions/BuildOptions ship defaults (1.0 / 32).
//
// Ownership contract (mirrors the old main.cpp wiring): `tree`, `embedder`,
// `store`, `calib`, `mutation_mutex`, and the pointed-to `worker`/`snapshot`
// must outlive every call. `worker` non-null means the modification ops
// (trigger_maintain, insert, build, reset) enqueue and return an ack instead of
// mutating synchronously; null is the synchronous test seam. `snapshot` is the
// published-tree atomic (shared_ptr to a CONST Tree) the reader ops (retrieve,
// stats, build's empty-tree guard) serve lock-free when a worker is wired; it
// must be non-null whenever `worker` is non-null. `mutation_mutex` is the
// WRITER-ONLY lock (never held by readers).
//
// CALLER CONTRACT — single thread: these ops assume ONE calling thread for the
// whole engine lifetime (the FFI host's rule, engine_api.hpp). The enqueue paths
// take no lock, so a second thread calling concurrently with the same engine
// would race the worker's queue and the writer-only mutex discipline; the
// lock-free reader snapshot only makes readers safe against the WORKER, not
// against another caller.

// retrieve(prompt, budget?) -> context. `budget` is the Context Budget in
// TOKENS; absent -> `default_budget`. core::retrieve/core::assemble_context
// exceptions propagate to the caller (invalid_argument/runtime_error/logic_error
// map to isError results engine-side).
EngineOpResult op_retrieve(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                           const setr::core::Calibration &calib, std::size_t default_budget,
                           std::mutex &mutation_mutex, MaintenanceWorker *worker,
                           std::atomic<std::shared_ptr<const setr::core::Tree>> *snapshot,
                           const nlohmann::json &arguments);

// trigger_maintain() -> ack / pass summary. With a worker wired, requests one
// asynchronous maintenance pass ("maintenance requested"); without one, runs
// maintain::trigger_maintain synchronously under the calibration passed in.
// Requires the Target LLM: when `llm` is disengaged the op returns the pinned
// kTargetLlmNotConfigured isError result.
//
// `oracle_space` describes `tree`'s id space and is IN/OUT: it is the space the
// synchronous pass loads the persisted oracle in, and the op sets it to
// `SavedArena` after a successful synchronous pass (that pass persists `tree`,
// so `tree`'s ids now define the store's). The async path ignores it — the
// worker owns its own oracle. See store::OracleIdSpace for the contract and for
// what a wrong space silently does.
EngineOpResult op_trigger_maintain(
    setr::core::Tree &tree, const setr::core::Embedder &embedder, setr::core::TreeStore &store,
    const std::optional<std::reference_wrapper<const setr::maintain::TargetLLM>> &llm,
    const setr::core::Calibration &calib, float epsilon, int faithfulness_threshold,
    std::size_t max_concurrency, float resolution, std::size_t k_neighbors,
    setr::store::OracleIdSpace &oracle_space, MaintenanceWorker *worker,
    const nlohmann::json &arguments);

// insert(assertion) -> ack / inserted summary. With a worker wired, enqueues
// the leaf insertion ("insert queued", never takes a lock); without one,
// performs the deterministic no-LLM insertion synchronously under the
// writer-only mutation_mutex. Blank assertion -> isError in BOTH paths.
EngineOpResult op_insert(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                         setr::core::TreeStore &store, std::mutex &mutation_mutex,
                         MaintenanceWorker *worker, const nlohmann::json &arguments);

// build(assertions) -> ack / build summary. With a worker wired, enqueues the
// initial build ("build queued"); without one, performs the full deterministic
// initial build synchronously. Guards, IN ORDER, each an isError result in BOTH
// paths: (1) no Target LLM; (2) a non-empty tree (with a worker the guard reads
// the published snapshot lock-free; without one it reads the live tree under
// the writer-only mutation_mutex); (3) an empty `assertions` array; (4) fewer
// than 2 assertions; (5) any non-string element; (6) any blank element.
EngineOpResult
op_build(setr::core::Tree &tree, const setr::core::Embedder &embedder, setr::core::TreeStore &store,
         const std::optional<std::reference_wrapper<const setr::maintain::TargetLLM>> &llm,
         std::mutex &mutation_mutex, float epsilon, std::size_t max_concurrency, float resolution,
         std::size_t k_neighbors, MaintenanceWorker *worker,
         std::atomic<std::shared_ptr<const setr::core::Tree>> *snapshot,
         const nlohmann::json &arguments);

// stats() -> structural summary. Read-only; serves the published snapshot
// lock-free when a worker is wired, else the live tree under the writer-only
// mutation_mutex.
EngineOpResult op_stats(setr::core::Tree &tree, std::mutex &mutation_mutex,
                        MaintenanceWorker *worker,
                        std::atomic<std::shared_ptr<const setr::core::Tree>> *snapshot,
                        const nlohmann::json &arguments);

// reset(archive_path?) -> ack / reset summary. With a worker wired, performs
// only the FILESYSTEM-SAFE archive-destination checks and enqueues a
// ResetMutation ("reset queued"; the worker runs the db-dependent guards, the
// archive copy, and the destructive sequence at apply time). Without a worker,
// performs the whole reset synchronously under the writer-only mutation_mutex
// and reports the pre-reset tallies; the synchronous path owns ALL boundary
// rejects as isError results (read-only store, blank archive_path, canonical
// self/sidecar destination, existing destination, WAL-mode store).
EngineOpResult op_reset(setr::core::Tree &tree, setr::store::SqliteTreeStore &store,
                        std::mutex &mutation_mutex, MaintenanceWorker *worker,
                        const nlohmann::json &arguments);

// setr_switch(source_path, archive_path?) -> switch summary. ADMIN surface:
// hot-switches the tracked database. Acquires the writer-only mutation_mutex
// and requires the worker to be idle ("setr_switch: worker busy, retry later"
// when it is not); on success republishes the tree snapshot so lock-free
// readers see the switched tree immediately. Owns ALL boundary rejects as
// isError results (read-only store, blank/non-regular source, canonical
// self/sidecar source, archive-vs-source self-clobber, the shared archive
// guards prefixed "setr_switch", a WAL-mode source, an invalid source db).
EngineOpResult op_setr_switch(setr::core::Tree &tree, setr::store::SqliteTreeStore &store,
                              std::mutex &mutation_mutex, MaintenanceWorker *worker,
                              std::atomic<std::shared_ptr<const setr::core::Tree>> *snapshot,
                              const nlohmann::json &arguments);

}  // namespace setr::app
