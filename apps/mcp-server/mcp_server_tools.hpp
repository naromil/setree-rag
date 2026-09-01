#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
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

// The in-process maintenance worker (host wiring, phase 1). Forward-declared so
// the tool registrations can take a pointer to it without pulling the worker's
// full definition into this header; the handlers only enqueue / query it.
class MaintenanceWorker;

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
//   * trigger_maintain() -> ack / summary
//     With a worker wired (phase 3), requests one asynchronous maintenance pass
//     (worker->request_maintain()) and returns the ack "maintenance requested".
//     Without a worker (test seam), runs maintain::trigger_maintain (one
//     maintenance pass gated on the calibration passed in — no pre-refresh)
//     against `tree`/`embedder`/`store`, then persists hierarchy atomically
//     (triggers incremental rebuild with hierarchy persistence via
//     save_tree_with_hierarchy; ADR-0023).
//     Requires the Target
//     LLM: `llm` is the abstract maintain::TargetLLM (never the concrete
//     OpenAiCompatibleLlm — the seam stays interface-typed); when the optional
//     is disengaged the tool returns an isError result ("TargetLLM not
//     configured — start server with --llm-base-url") so the server still boots
//     and serves retrieve without any LLM config.
//
//   * insert(assertion) -> ack / inserted summary
//     With a worker wired (phase 3), enqueues the leaf insertion
//     (worker->enqueue_insert) and returns the ack "insert queued" — the worker
//     path NEVER takes a lock; the worker applies it asynchronously. Without a
//     worker (test seam), performs the deterministic, no-LLM leaf insertion
//     (maintain::insert_leaf; persists hierarchy atomically) synchronously
//     under the writer-only mutation_mutex. The handler owns ONE boundary reject
//     as an isError result in BOTH paths: a blank assertion. A legacy leaf-root
//     tree (the single-leaf build shape) is no longer refused — insert_leaf
//     wraps the leaf root in an internal frame at apply time (ADR-0024), so the
//     insert succeeds in both paths. The synchronous path reports the new leaf's
//     id and the affected ancestor chain.
//
//   * build(assertions) -> ack / build summary
//     With a worker wired (phase 3), enqueues the initial build
//     (worker->enqueue_build) and returns the ack "build queued"; the worker
//     builds asynchronously. Without a worker (test seam), performs the full
//     deterministic initial build (maintain::build_tree; LLM required for
//     summarization) synchronously. Guards, IN ORDER, each an isError result in
//     BOTH paths: (1) no Target LLM — the pinned kTargetLlmNotConfigured
//     message, uniform for every call (the 1-assertion shape build_tree could
//     serve without the LLM is closed by guard (4), not this gate); (2) a
//     non-empty tree — build only replaces an empty store (with a worker wired
//     the guard reads the published snapshot lock-free; without a worker it
//     reads the live tree under the writer-only mutation_mutex — the worker
//     re-checks at apply time); (3) an empty `assertions` array (the schema's
//     minItems: 1 is advisory; the handler owns the boundary reject); (4) fewer
//     than 2 assertions — the 1-assertion build shape is a dead end: a leaf root
//     that insert cannot grow and trigger_maintain never visits (its gate is
//     metric-only), so it is rejected regardless of the LLM; (5) any non-string
//     element (nlohmann's type_error is not in the dispatch allowlist and would
//     escape as -32603); (6) any blank element. The synchronous path wires
//     BuildOptions with summarize.epsilon = epsilon (absolute) and
//     faithfulness_threshold from the server config (default 60) plus
//     max_concurrency from the server config (0 = auto = up to 256 in-flight
//
//   * build(assertions) -> ack / build summary
//     With a worker wired (phase 3), enqueues the initial build
//     (worker->enqueue_build) and returns the ack "build queued"; the worker
//     builds asynchronously. Without a worker (test seam), performs the full
//     deterministic initial build (maintain::build_tree; LLM required for
//     summarization) synchronously. Guards, IN ORDER, each an isError result in
//     BOTH paths: (1) no Target LLM — the pinned kTargetLlmNotConfigured
//     message, uniform for every call (the 1-assertion shape build_tree could
//     serve without the LLM is closed by guard (4), not this gate); (2) a
//     non-empty tree — build only replaces an empty store (with a worker wired
//     the guard reads the published snapshot lock-free; the worker re-checks at
//     apply time); (3) an empty `assertions` array (the schema's
//     minItems: 1 is advisory; the handler owns the boundary reject); (4) fewer
//     than 2 assertions — the 1-assertion build shape is a dead end: a leaf root
//     that insert cannot grow and trigger_maintain never visits (its gate is
//     metric-only), so it is rejected regardless of the LLM; (5) any non-string
//     element (nlohmann's type_error is not in the dispatch allowlist and would
//     escape as -32603); (6) any blank element. The synchronous path wires
//     BuildOptions with summarize.epsilon = epsilon (absolute) and
//     faithfulness_threshold from the server config (default 60) plus
//     max_concurrency from the server config (0 = auto = up to 256 in-flight
//     calls per level, 1 = serial, >= 2 = explicit cap; ADR-0015 §1) and
//     resolution/k_neighbors from the server config (defaults 1.0 / 32,
//     file-only); on success the built arena replaces `tree` via a plain value
//     move (ids stable, so result.root stays valid; build_tree builds a local
//     arena and persists hierarchy atomically via save_tree_with_hierarchy, so on
//     throw neither `tree` nor `store` is touched).
//
//   * stats() -> structural summary
//     Read-only. Reports the arena's node/leaf/internal counts, root id, root
//     subtree_depth, root text (the birth root from insert_leaf carries an EMPTY
//     text — tolerated), and max arity.
//
// The handlers capture `tree`, `embedder`, `store`, `calib`, and `llm` by
// reference — all must outlive `server`. `worker` is an optional pointer to the
// in-process maintenance worker (phase 3): when non-null, the modification tools
// (trigger_maintain, insert, build, reset) enqueue and return an ack instead of
// mutating synchronously; when null (the test seam), they fall back to the
// synchronous path so existing tests keep working. `worker` must outlive
// `server` when given. `snapshot` is the published-tree atomic (shared_ptr to a
// CONST Tree) the reader tools (retrieve, stats, build's empty-tree guard) serve
// lock-free when a worker is wired — it is republished by the worker at the end
// of every drain and by setr_switch after a swap; it must outlive `server` when
// given. `mutation_mutex` is the WRITER-ONLY lock (never held by readers):
// it excludes the worker's drain from the setr_switch handler and the no-worker
// seams.
//
// The maintenance pass runs under MaintainOptions{.epsilon = epsilon, k_anchor = 3,
// faithfulness_threshold, resolution, k_neighbors}: the pass gates (the
// maintenance gate) run on the calibration passed in — trigger_maintain no longer
// refreshes internally — while ε, threshold, resolution, k_neighbors carry the
// in-memory config at handler entry (see mcp_server_tools.cpp). build wires the
// same ε/resolution/k_neighbors into BuildOptions at its handler entry. resolution
// and k_neighbors are file-only (calibration.resolution / k_neighbors) and default
// to MaintainOptions/BuildOptions ship defaults (1.0 / 32); existing tests rely on
// the defaults (TODO: update tests/mcp/maintenance_worker_test.cpp if wiring changes).
void register_default_tools(
    setr::mcp::McpServer &server, setr::core::Tree &tree, const setr::core::Embedder &embedder,
    setr::core::TreeStore &store,
    const std::optional<std::reference_wrapper<const setr::maintain::TargetLLM>> &llm,
    setr::core::Calibration &calib, std::size_t default_budget, std::mutex &mutation_mutex,
    float epsilon = 1.0F, int faithfulness_threshold = 60, std::size_t max_concurrency = 0,
    float resolution = 1.0F, std::size_t k_neighbors = 32, MaintenanceWorker *worker = nullptr,
    std::atomic<std::shared_ptr<const setr::core::Tree>> *snapshot = nullptr);
// Legacy overload for existing tests that pass worker as the 11th positional arg
// (pre-resolution wiring). Forwards with ship defaults for resolution/k_neighbors
// and a null snapshot (the legacy callers are all no-worker seams).
inline void register_default_tools(
    setr::mcp::McpServer &server, setr::core::Tree &tree, const setr::core::Embedder &embedder,
    setr::core::TreeStore &store,
    const std::optional<std::reference_wrapper<const setr::maintain::TargetLLM>> &llm,
    setr::core::Calibration &calib, std::size_t default_budget, std::mutex &mutation_mutex,
    float epsilon, int faithfulness_threshold, std::size_t max_concurrency,
    MaintenanceWorker *worker) {
    register_default_tools(server, tree, embedder, store, llm, calib, default_budget,
                           mutation_mutex, epsilon, faithfulness_threshold, max_concurrency, 1.0F,
                           32, worker);
}
// Registers the two dev-facing ADMIN tools — the SIXTH and SEVENTH tools,
// complementing the locked v0 five. Registration order is retrieve,
// trigger_maintain, insert, build, stats, reset, setr_switch (main.cpp calls
// register_dev_tools right after register_default_tools). Takes the CONCRETE
// store::SqliteTreeStore (not the core::TreeStore interface) because both tools
// drive the store's lifecycle: close(), file deletion/replacement, reopen().
//
//     performs only the FILESYSTEM-SAFE argument checks (blank archive_path,
//     a destination that is canonically the db or one of its `-wal`/`-shm`/
//     `-journal` siblings, a destination that already exists) and enqueues a
//     ResetMutation (worker->enqueue_reset(archive_path)), returning the ack
//     "reset queued"; the WORKER performs the archive (the full guard set
//     including the db-dependent guards — read-only store "reset requires a
//     read-write store", WAL journal mode "reset supports rollback-journal dbs"
//     — and the copy) and the destructive sequence asynchronously (close, delete
//     the db file with sidecars FIRST and the db LAST, reopen a fresh empty
//     store, replace the in-memory `tree` with an empty arena and reset
//     hierarchy state (HierarchyState cleared; baseline reload retired per
//     ADR-0023). db access happens inside the worker, never on the handler
//     thread while the worker owns the connection. NOTE: db-dependent
//     rejections now surface ASYNCHRONOUSLY in the worker log, not as tool
//     isError results — the client ack is always "reset queued" once the
//     filesystem-safe checks pass; on any refusal/copy failure the worker aborts
//     that reset mutation and logs. Without a worker (test seam), the handler
//     performs the whole reset synchronously and reports the pre-reset tallies.
//     The no-worker seam owns ALL boundary rejects as isError results:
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
//     a copy failure aborts the reset with NOTHING destroyed and the store
//     still open. Post-failure recovery (synchronous path): any real failure
//     after close attempts a reopen of whatever remains (the old db is deleted
//     LAST, so a mid-sequence failure leaves it intact and reopens it; the tree
//     is NOT cleared); if the reopen itself fails, the store stays closed and
//     the server MUST be restarted. Handler exceptions match the other tools
//     (runtime_error and friends -> isError via the dispatch allowlist).
//
//   * setr_switch(source_path, archive_path?) -> switch summary
//     ADMIN surface — hot-switches the TRACKED database: it copies another setr
//     db file's state into the file the server currently tracks (existing tracked
//     data is lost; the server keeps tracking the same file path — it does NOT
//     (the sole writer): the handler acquires the WRITER-ONLY mutation_mutex
//     and requires the worker to be idle (worker->is_idle() — queue empty AND
//     not mid-drain); if the worker is busy it returns the isError
//     "setr_switch: worker busy, retry later". On success the handler
//     republishes the tree snapshot so lock-free readers see the switched tree
//     immediately. The handler owns ALL boundary rejects as isError results:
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
//     FIRST and the temp is renamed over the db LAST, so any real failure
//     leaves the old db intact and reopens it (the tree is NOT replaced); if the
//     reopen itself fails, the store stays closed and the server MUST be
//     restarted. On success the in-memory `tree` is replaced by the pre-flight-
//     loaded source tree and hierarchy state is reloaded from the switched db
//     (via worker->reload_hierarchy(); baseline reload retired per ADR-0023).
//     Handler exceptions match the other tools
//     (runtime_error and friends -> isError via the dispatch allowlist).
void register_dev_tools(setr::mcp::McpServer &server, setr::core::Tree &tree,
                        setr::store::SqliteTreeStore &store, setr::core::Calibration &calib,
                        std::mutex &mutation_mutex, MaintenanceWorker *worker = nullptr,
                        std::atomic<std::shared_ptr<const setr::core::Tree>> *snapshot = nullptr);

}  // namespace setr::app
