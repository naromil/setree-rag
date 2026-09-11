#include "engine_ops.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "archive_helpers.hpp"
#include "maintenance_worker.hpp"
#include "setr/core/context.hpp"
#include "setr/core/query.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/insert_leaf.hpp"
#include "setr/store/store_helpers.hpp"

namespace setr::app {
namespace {

// The pinned message for any tool call that needs the Target LLM when none is
// engaged. The engine deliberately boots without LLM config (retrieve works);
// trigger_maintain and build are the surfaces that need it.
constexpr const char *kTargetLlmNotConfigured =
    "TargetLLM not configured — start server with --llm-base-url";

// Node and leaf counts come from Tree's maintained counters (size(),
// leaf_count()); the single pass over the arena only computes max_arity.
struct ArenaTallies {
    std::size_t nodes{0};
    std::size_t leaves{0};
    std::size_t max_arity{0};
};

ArenaTallies tally_arena(const core::Tree &tree) {
    ArenaTallies tallies;
    tallies.nodes = tree.size();
    tallies.leaves = tree.leaf_count();
    for (const core::NodeId id : core::collect_all_ids(tree)) {
        tallies.max_arity = std::max(tallies.max_arity, tree.node(id).child_ids.size());
    }
    return tallies;
}

// An ancestor chain ([accepting_parent, ..., root]) as "id1, id2, ..." ("" for an
// empty chain).
std::string join_ids(const std::vector<core::NodeId> &ids) {
    std::string joined;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) {
            joined += ", ";
        }
        joined += std::to_string(ids[i]);
    }
    return joined;
}

std::string describe_pass(const maintain::MaintainPassResult &pass) {
    return "maintenance pass complete: nodes_processed=" + std::to_string(pass.nodes_processed) +
           ", nodes_re_summarized=" + std::to_string(pass.nodes_re_summarized) +
           ", errors=" + std::to_string(pass.errors) +
           ", levels_rebuilt=" + std::to_string(pass.levels_rebuilt) +
           ", parents_created=" + std::to_string(pass.parents_created) +
           ", wrappers_created=" + std::to_string(pass.wrappers_created) +
           ", empty_nodes=" + std::to_string(pass.empty_nodes) +
           ", reused_nodes=" + std::to_string(pass.reused_nodes);
}

// Thin wrapper over the store's canonical sidecar remover (the ONE destructive
// sequence helper in setr/store/store_helpers.hpp).
std::optional<std::string> remove_sidecars(store::SqliteTreeStore &store, std::string_view tool) {
    return store::remove_store_sidecars(store, tool);
}

// The shared reset/switch reopen: reopens the (fresh or switched) store.
// If the reopen throws (std::runtime_error) it propagates
// to the caller (-> isError); the store stays closed and the server must
// be restarted.
void reopen_store(store::SqliteTreeStore &store) {
    store.reopen();
}

// The pre-mutation arena snapshot both reset and switch report in their result
// texts: the tallies (nodes/leaves) and the root id as text ("" for an empty
// arena).
struct ArenaSnapshot {
    ArenaTallies tallies;
    std::string root_text;
};

ArenaSnapshot snapshot_arena(const core::Tree &tree) {
    return {tally_arena(tree), tree.empty() ? std::string() : std::to_string(tree.root())};
}

}  // namespace

EngineOpResult op_retrieve(core::Tree &tree, const core::Embedder &embedder,
                           const core::Calibration &calib, std::size_t default_budget,
                           std::mutex &mutation_mutex, MaintenanceWorker *worker,
                           std::atomic<std::shared_ptr<const core::Tree>> *snapshot,
                           const nlohmann::json &arguments) {
    // Semantic checks ONLY (the TS tool layer already validated shape,
    // types, and required fields against the schema).
    const std::string prompt = arguments.at("prompt").get<std::string>();
    if (prompt.empty()) {
        return EngineOpResult{"retrieve: prompt must not be empty", /*is_error=*/true};
    }

    std::size_t budget = default_budget;
    const auto budget_it = arguments.find("budget");
    if (budget_it != arguments.end()) {
        // The TS layer guarantees an integer here, but nlohmann stores values
        // above INT64_MAX as number_unsigned — the signed get() below would
        // throw json::type_error, mapping to an internal error. Reject early as
        // a tool-level isError instead.
        if (budget_it->is_number_unsigned() &&
            budget_it->get<std::uint64_t>() >
                static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            return EngineOpResult{"retrieve: budget too large", /*is_error=*/true};
        }
        // The explicit int64 -> size_t conversion happens only after the
        // >= 1 boundary reject (satisfies -Wconversion -Wsign-conversion).
        const std::int64_t requested = budget_it->get<std::int64_t>();
        if (requested < 1) {
            return EngineOpResult{"retrieve: budget must be at least 1", /*is_error=*/true};
        }
        budget = static_cast<std::size_t>(requested);
    }

    const core::TreeCover cut = [&] {
        if (worker != nullptr && snapshot != nullptr) {
            // Lock-free reader path: serve the worker's latest published
            // snapshot (a const copy) — readers never block on a
            // mid-drain tree.
            const std::shared_ptr<const core::Tree> snap = snapshot->load();
            return core::retrieve(*snap, embedder, calib, prompt, budget);
        }
        // No-worker test seam: mutation_mutex is the WRITER-only lock —
        // a reader takes it briefly around the live tree (the drain
        // holds it for its whole run).
        std::lock_guard<std::mutex> lock(mutation_mutex);
        return core::retrieve(tree, embedder, calib, prompt, budget);
    }();
    const std::string context = core::assemble_context(cut, budget);
    return EngineOpResult{context, /*is_error=*/false};
}

EngineOpResult
op_trigger_maintain(core::Tree &tree, const core::Embedder &embedder, core::TreeStore &store,
                    const std::optional<std::reference_wrapper<const maintain::TargetLLM>> &llm,
                    const core::Calibration &calib, float epsilon, int faithfulness_threshold,
                    std::size_t max_concurrency, float resolution, std::size_t k_neighbors,
                    store::OracleIdSpace &oracle_space, MaintenanceWorker *worker,
                    const nlohmann::json &) {
    // Guard — the LLM gate, UNCONDITIONAL: every pass requires the Target
    // LLM for summarization. The engine deliberately boots without LLM
    // config (retrieve works); trigger_maintain is one of the surfaces
    // that needs it.
    if (!llm.has_value()) {
        return EngineOpResult{kTargetLlmNotConfigured, /*is_error=*/true};
    }
    // With a worker wired, request an asynchronous pass and ack immediately;
    // the worker runs incremental rebuild with hierarchy persistence
    // (baseline reload retired per ADR-0023). The worker holds its own oracle
    // across drains, so it never re-derives an id space.
    if (worker != nullptr) {
        worker->request_maintain();
        return EngineOpResult{"maintenance requested", /*is_error=*/false};
    }
    // Synchronous fallback (no worker — the test seam): run the pass
    // here and report its summary, exactly as before.
    // ε and faithfulness_threshold are taken HERE from the in-memory
    // config at op entry (epsilon is absolute, no baseline scaling).
    const maintain::MaintainOptions opts{.epsilon = epsilon,
                                         .faithfulness_threshold = faithfulness_threshold,
                                         .resolution = resolution,
                                         .k_neighbors = k_neighbors,
                                         .max_concurrency = max_concurrency};
    const maintain::MaintainPassResult pass =
        maintain::trigger_maintain(tree, embedder, llm->get(), store, oracle_space, calib, opts);
    // The flip below happens ONLY on the success path, and that ordering is
    // deliberate rather than incidental:
    //
    //   * On success the pass persisted `tree` (save_tree_with_hierarchy), so
    //     this arena's ids now DEFINE the store's node ids and the identity
    //     reading is the truthful one. Flipping before the pass instead would be
    //     a LIE for the first pass after boot, whose arena is a load_tree image
    //     of a possibly gapped store — exactly the mismatch OracleIdSpace exists
    //     to catch.
    //   * On a throw after incremental_rebuild mutated the arena (store
    //     unwritten), the space stays as it was. That is safe when it was
    //     already SavedArena: the arena is append-only and ids are never reused,
    //     so the store's older ids remain valid ids of the same nodes and every
    //     one is still < the grown arena.size(). When it was still LoadedTree
    //     (a first pass that failed), the store's row count no longer matches
    //     the grown arena, so the next load THROWS the "use SavedArena" error
    //     rather than silently ranking ids into the wrong nodes — a loud failure
    //     in preference to the pre-fix silent misread. Reachable only through
    //     this no-worker test seam; the production engine always wires a worker,
    //     whose oracle lives in memory across drains.
    oracle_space = store::OracleIdSpace::SavedArena;
    return EngineOpResult{describe_pass(pass), /*is_error=*/false};
}

EngineOpResult op_insert(core::Tree &tree, const core::Embedder &embedder, core::TreeStore &store,
                         std::mutex &mutation_mutex, MaintenanceWorker *worker,
                         const nlohmann::json &arguments) {
    const std::string assertion = arguments.at("assertion").get<std::string>();
    if (is_blank(assertion)) {
        return EngineOpResult{"insert: assertion must not be blank", /*is_error=*/true};
    }
    // With a worker wired, enqueue the leaf insertion and ack
    // immediately — the worker path NEVER takes a lock. A legacy
    // leaf-root tree is wrapped into an internal frame by insert_leaf at
    // apply time (ADR-0024), so there is no refusal to pre-check; the
    // worker applies the insert (and runs a maintenance pass)
    // asynchronously with hierarchy persistence (baseline reload retired
    // per ADR-0023).
    if (worker != nullptr) {
        worker->enqueue_insert(assertion);
        return EngineOpResult{"insert queued", /*is_error=*/false};
    }
    // Synchronous fallback (no worker — the test seam): deterministic,
    // no-LLM insertion under the writer-only mutation_mutex; persists
    // hierarchy atomically inside (baseline reload retired per
    // ADR-0023).
    std::lock_guard<std::mutex> lock(mutation_mutex);
    const maintain::InsertResult result = maintain::insert_leaf(tree, embedder, store, assertion);
    return EngineOpResult{"inserted: id=" + std::to_string(result.new_node) + " affected_path=[" +
                              join_ids(result.affected_path) + "]",
                          /*is_error=*/false};
}

EngineOpResult op_build(core::Tree &tree, const core::Embedder &embedder, core::TreeStore &store,
                        const std::optional<std::reference_wrapper<const maintain::TargetLLM>> &llm,
                        std::mutex &mutation_mutex, float epsilon, std::size_t max_concurrency,
                        float resolution, std::size_t k_neighbors, MaintenanceWorker *worker,
                        std::atomic<std::shared_ptr<const core::Tree>> *snapshot,
                        const nlohmann::json &arguments) {
    // Guard 1 — the LLM gate, UNCONDITIONAL: every build call requires the
    // Target LLM for summarization (the 1-assertion shape build_tree could
    // serve without it is closed by the size guard below, not this gate).
    if (!llm.has_value()) {
        return EngineOpResult{kTargetLlmNotConfigured, /*is_error=*/true};
    }
    // Guard 2 — build replaces an empty store only. With a worker wired,
    // the guard reads the published snapshot (lock-free — the worker
    // re-checks at apply time); without a worker (test seam) it reads the
    // live tree under the writer-only mutation_mutex.
    std::size_t occupied_nodes = 0;
    {
        if (worker != nullptr && snapshot != nullptr) {
            const std::shared_ptr<const core::Tree> snap = snapshot->load();
            occupied_nodes = snap->empty() ? 0 : tally_arena(*snap).nodes;
        } else {
            std::lock_guard<std::mutex> lock(mutation_mutex);
            occupied_nodes = tree.empty() ? 0 : tally_arena(tree).nodes;
        }
    }
    if (occupied_nodes > 0) {
        return EngineOpResult{"build: tree is not empty (" + std::to_string(occupied_nodes) +
                                  " nodes) — build only replaces an empty store",
                              /*is_error=*/true};
    }
    // Guard 3 — the TS layer checks required-presence and top-level types only;
    // the schema's minItems: 1 is advisory (same as retrieve's budget minimum).
    const nlohmann::json &assertions = arguments.at("assertions");
    if (assertions.empty()) {
        return EngineOpResult{"build: assertions must not be empty", /*is_error=*/true};
    }
    // Guard 4 — a 1-assertion build is a dead end: the 1-leaf path yields a
    // leaf root that insert cannot grow and trigger_maintain never visits
    // (its maintenance gate is metric-only), so reject at the boundary.
    if (assertions.size() < 2) {
        return EngineOpResult{"build: assertions must contain at least 2 assertions",
                              /*is_error=*/true};
    }
    // Guard 5 — per-element type: nlohmann's type_error is NOT an engine-side
    // isError path and would escape as an internal error; reject per-index.
    for (std::size_t i = 0; i < assertions.size(); ++i) {
        if (!assertions[i].is_string()) {
            return EngineOpResult{"build: assertions[" + std::to_string(i) + "] must be a string",
                                  /*is_error=*/true};
        }
    }
    // Guard 6 — blank entries (build_tree would throw invalid_argument).
    for (std::size_t i = 0; i < assertions.size(); ++i) {
        if (is_blank(assertions[i].get<std::string>())) {
            return EngineOpResult{"build: assertions[" + std::to_string(i) + "] must not be blank",
                                  /*is_error=*/true};
        }
    }

    // With a worker wired, enqueue the build and ack immediately;
    // the worker builds asynchronously with hierarchy persistence
    // (baseline reload retired per ADR-0023).
    if (worker != nullptr) {
        std::vector<std::string> texts;
        texts.reserve(assertions.size());
        for (const auto &item : assertions) {
            texts.push_back(item.get<std::string>());
        }
        worker->enqueue_build(std::move(texts));
        return EngineOpResult{"build queued", /*is_error=*/false};
    }

    // Synchronous fallback (no worker — the test seam): build here and
    // report the summary, exactly as before.
    std::lock_guard<std::mutex> lock(mutation_mutex);
    std::vector<maintain::LeafInput> leaves;
    leaves.reserve(assertions.size());
    for (const auto &item : assertions) {
        leaves.push_back(maintain::LeafInput{item.get<std::string>()});
    }

    maintain::BuildOptions opts;
    // ε is absolute (no baseline scaling); max_concurrency comes from
    // the engine config (0 = auto = up to 256 in-flight calls per level,
    // 1 = serial, >= 2 = explicit cap). resolution/k_neighbors carry the
    // in-memory config (defaults 1.0 / 32). The rest of BuildOptions stays
    // at the ship defaults.
    opts.resolution = resolution;
    opts.k_neighbors = k_neighbors;
    opts.summarize.epsilon = epsilon;
    opts.max_concurrency = max_concurrency;

    // build_tree clusters a LOCAL arena and persists it inside via
    // save_tree. Adopt the arena only on success (plain value move;
    // ids stay stable, so `result.root` remains valid).
    maintain::BuildResult result = maintain::build_tree(leaves, embedder, llm->get(), store, opts);
    tree = std::move(result.tree);

    const core::Node &root_node = tree.node(result.root);
    const ArenaTallies tallies = tally_arena(tree);
    return EngineOpResult{"build complete: nodes=" + std::to_string(tallies.nodes) +
                              " leaves=" + std::to_string(tallies.leaves) +
                              " root=" + std::to_string(result.root) +
                              " depth=" + std::to_string(root_node.subtree_depth),
                          /*is_error=*/false};
}

EngineOpResult op_stats(core::Tree &tree, std::mutex &mutation_mutex, MaintenanceWorker *worker,
                        std::atomic<std::shared_ptr<const core::Tree>> *snapshot,
                        const nlohmann::json &) {
    if (worker != nullptr && snapshot != nullptr) {
        // Lock-free reader path: tally the latest published snapshot.
        const std::shared_ptr<const core::Tree> snap = snapshot->load();
        if (snap->empty()) {
            return EngineOpResult{"empty tree: 0 nodes", /*is_error=*/false};
        }
        const core::Node &root_node = snap->node(snap->root());
        const ArenaTallies tallies = tally_arena(*snap);
        return EngineOpResult{"stats: nodes=" + std::to_string(tallies.nodes) +
                                  " leaves=" + std::to_string(tallies.leaves) +
                                  " internal=" + std::to_string(tallies.nodes - tallies.leaves) +
                                  " root=" + std::to_string(root_node.id) +
                                  " depth=" + std::to_string(root_node.subtree_depth) +
                                  " root_text=" + root_node.text +
                                  " max_arity=" + std::to_string(tallies.max_arity),
                              /*is_error=*/false};
    }
    // No-worker test seam: mutation_mutex is the WRITER-only lock — a
    // reader takes it briefly around the live tree (the drain holds it
    // for its whole run).
    std::lock_guard<std::mutex> lock(mutation_mutex);
    if (tree.empty()) {
        return EngineOpResult{"empty tree: 0 nodes", /*is_error=*/false};
    }
    const core::Node &root_node = tree.node(tree.root());
    const ArenaTallies tallies = tally_arena(tree);
    return EngineOpResult{"stats: nodes=" + std::to_string(tallies.nodes) +
                              " leaves=" + std::to_string(tallies.leaves) +
                              " internal=" + std::to_string(tallies.nodes - tallies.leaves) +
                              " root=" + std::to_string(root_node.id) +
                              " depth=" + std::to_string(root_node.subtree_depth) + " root_text=" +
                              root_node.text + " max_arity=" + std::to_string(tallies.max_arity),
                          /*is_error=*/false};
}

EngineOpResult op_reset(core::Tree &tree, store::SqliteTreeStore &store, std::mutex &mutation_mutex,
                        MaintenanceWorker *worker, const nlohmann::json &arguments) {
    // With a worker wired, perform ONLY the filesystem-safe
    // argument checks (blank, canonical self/sidecar, exists) and
    // enqueue; the worker runs the db-dependent guards (read-only
    // store, WAL journal mode), the archive copy, and the destructive
    // sequence at apply time (db access must never race the worker's
    // connection), so those rejections surface ASYNCHRONOUSLY in the
    // worker log and the client ack is "reset queued".
    if (worker != nullptr) {
        std::optional<std::string> archive;
        const auto archive_it = arguments.find("archive_path");
        if (archive_it != arguments.end()) {
            const std::string archive_path = archive_it->get<std::string>();
            if (const std::optional<std::string> error =
                    validate_archive_destination(store, archive_path, "reset")) {
                return EngineOpResult{*error, /*is_error=*/true};
            }
            archive = archive_path;
        }
        worker->enqueue_reset(std::move(archive));
        return EngineOpResult{"reset queued", /*is_error=*/false};
    }

    // No-worker synchronous seam (test): the whole reset here, unchanged.
    // Guard 1 — a read-only store can never be reset: its connection
    // stays read-only across reopen and its file must be deleted.
    if (const std::optional<std::string> error = require_read_write_store(store, "reset")) {
        return EngineOpResult{*error, /*is_error=*/true};
    }

    // Hold the writer-only mutation_mutex for the whole handler: the
    // archive copy reads the live db file, which the worker (the sole
    // writer) mutates during a drain — locking prevents a torn archive
    // copy.
    std::lock_guard<std::mutex> lock(mutation_mutex);

    // archive_path is optional; when present it must pass every boundary
    // guard of the shared archive helper (which also performs the copy).
    // The destination is client-controlled and the copy is a filesystem
    // write — this is a trusted/admin surface.
    std::optional<std::string> archive;
    const auto archive_it = arguments.find("archive_path");
    if (archive_it != arguments.end()) {
        const std::string archive_path = archive_it->get<std::string>();
        if (const std::optional<std::string> error =
                archive_current_db(store, archive_path, "reset")) {
            return EngineOpResult{*error, /*is_error=*/true};
        }
        archive = archive_path;
    }

    // Synchronous fallback (no worker — the test seam): perform the whole
    // reset here, exactly as before.

    // Snapshot the pre-reset arena BEFORE any mutation so the result text
    // reports what was cleared (nodes/leaves/root).
    const ArenaSnapshot arena_snapshot = snapshot_arena(tree);
    const bool was_empty = tree.empty();

    // Destructive sequence: close, then remove the sidecars FIRST and the
    // db LAST, so any real failure leaves the old db intact for reopen.
    // An absent sidecar (clear error_code, remove returns false) counts
    // as success.
    store.close();

    if (const std::optional<std::string> error = remove_sidecars(store, "reset")) {
        return EngineOpResult{*error, /*is_error=*/true};
    }
    std::error_code db_remove_ec;
    std::filesystem::remove(store.db_path(), db_remove_ec);
    if (db_remove_ec) {
        store.reopen();
        return EngineOpResult{"reset: failed to remove db " + store.db_path().string() + ": " +
                                  db_remove_ec.message(),
                              /*is_error=*/true};
    }

    // Reopen a fresh empty store. If this throws (std::runtime_error) it
    // propagates to the caller (-> isError); the store stays
    // closed and the server must be restarted (the old db is gone).
    reopen_store(store);

    tree = core::Tree{};

    if (was_empty) {
        return EngineOpResult{"reset complete: tree was already empty", /*is_error=*/false};
    }

    std::string result =
        "reset complete: tree cleared (was nodes=" + std::to_string(arena_snapshot.tallies.nodes) +
        " leaves=" + std::to_string(arena_snapshot.tallies.leaves) +
        " root=" + arena_snapshot.root_text + ")";
    if (archive.has_value()) {
        result += " archived=" + *archive;
    }
    result += " store is empty (0 nodes)";
    return EngineOpResult{result, /*is_error=*/false};
}

EngineOpResult op_setr_switch(core::Tree &tree, store::SqliteTreeStore &store,
                              std::mutex &mutation_mutex, MaintenanceWorker *worker,
                              std::atomic<std::shared_ptr<const core::Tree>> *snapshot,
                              const nlohmann::json &arguments) {
    // Guard 1 — a read-only store can never be switched: its connection
    // stays read-only across reopen and its file must be replaced.
    if (const std::optional<std::string> error = require_read_write_store(store, "setr_switch")) {
        return EngineOpResult{*error, /*is_error=*/true};
    }

    const std::string source_path = arguments.at("source_path").get<std::string>();
    // Guard 2 — blank is a usage error (mirrors the `--config ""` strictness).
    if (is_blank(source_path)) {
        return EngineOpResult{"setr_switch: source_path must not be blank", /*is_error=*/true};
    }
    // Guard 3 — the source must be a regular file (a missing path, directory,
    // or special file cannot be a setr db).
    std::error_code source_ec;
    if (!std::filesystem::is_regular_file(source_path, source_ec) || source_ec) {
        return EngineOpResult{"setr_switch: source_path is not a regular file", /*is_error=*/true};
    }
    // Guard 4 — no self-clobber: the source must not be (canonically) the
    // tracked db or any of its sidecars (the switch would copy the live
    // store onto itself). The db path is canonicalized once; the sidecars
    // derive from that canonical form so every comparison shares a single
    // resolution.
    const std::filesystem::path canonical_db = std::filesystem::weakly_canonical(store.db_path());
    const std::filesystem::path canonical_source = std::filesystem::weakly_canonical(source_path);
    if (canonical_source == canonical_db) {
        return EngineOpResult{"setr_switch: source_path must not be the tracked db file",
                              /*is_error=*/true};
    }
    for (const std::filesystem::path &sidecar : db_sidecars(canonical_db)) {
        if (canonical_source == std::filesystem::weakly_canonical(sidecar)) {
            return EngineOpResult{"setr_switch: source_path must not be a tracked db sidecar (" +
                                      sidecar.string() + ")",
                                  /*is_error=*/true};
        }
    }

    // archive_path is optional; when present it must pass the no-self-clobber
    // guard against the SOURCE (a cheap guard, checked up front), then the
    // source pre-flight, then every boundary guard of the shared archive
    // helper (which also performs the copy).
    std::optional<std::string> archive;
    const auto archive_it = arguments.find("archive_path");
    if (archive_it != arguments.end()) {
        const std::string archive_path = archive_it->get<std::string>();
        // Guard 5 — the archive must not be the source db (the switch would
        // clobber the very file it is copying from).
        if (std::filesystem::weakly_canonical(archive_path) == canonical_source) {
            return EngineOpResult{"setr_switch: archive_path must not be the source db file",
                                  /*is_error=*/true};
        }
        archive = archive_path;
    }

    // setr_switch must NOT race the worker (the sole writer to the tree):
    // acquire the WRITER-ONLY mutation_mutex for the whole switch and
    // require the worker to be idle (queue empty AND not mid-drain).
    // Acquiring mutation_mutex already blocks until any in-flight drain
    // completes; the is_idle() check additionally refuses a switch while
    // mutations are queued but not yet drained. If the worker is busy,
    // fail loudly and let the client retry.
    std::lock_guard<std::mutex> lock(mutation_mutex);
    if (worker != nullptr && !worker->is_idle()) {
        return EngineOpResult{"setr_switch: worker busy, retry later", /*is_error=*/true};
    }

    // Pre-flight: open the source read-only and load its tree BEFORE any
    // destructive step (and before the archive copy, so a refused switch
    // produces no side-effect archive file). A WAL-mode source cannot be
    // switched (its `-wal` file would carry uncheckpointed pages). An
    // empty source is legal — the switch lands on an empty tree.
    store::SqliteTreeStore source_store(source_path, /*read_only=*/true);
    std::string source_journal_mode;
    try {
        source_journal_mode = source_store.journal_mode();
    } catch (const std::runtime_error &ex) {
        return EngineOpResult{"setr_switch: source is not a valid setr db: " +
                                  std::string(ex.what()),
                              /*is_error=*/true};
    }
    if (source_journal_mode == "wal") {
        return EngineOpResult{"setr_switch supports rollback-journal source dbs",
                              /*is_error=*/true};
    }
    core::Tree source_tree;
    try {
        source_tree = source_store.load_tree();
    } catch (const std::runtime_error &ex) {
        if (std::string_view(ex.what()) != store::kEmptyStoreMessage) {
            return EngineOpResult{"setr_switch: source is not a valid setr db: " +
                                      std::string(ex.what()),
                                  /*is_error=*/true};
        }
        // An empty source: source_tree stays the empty arena.
    }

    // Snapshot the pre-switch tallies BEFORE any mutation so the result
    // text reports what was replaced.
    const ArenaSnapshot arena_snapshot = snapshot_arena(tree);

    // Copy the source to a temp sibling of the tracked db, then rename it
    // over the tracked db (atomic on POSIX). overwrite_existing makes a
    // leftover temp from a prior failed attempt harmless. This copy runs
    // BEFORE the archive copy so a temp-copy failure leaves no side-effect
    // archive file behind.
    const std::filesystem::path temp_path = store.db_path().string() + ".switch-tmp";
    try {
        std::filesystem::copy_file(source_path, temp_path,
                                   std::filesystem::copy_options::overwrite_existing);
    } catch (const std::filesystem::filesystem_error &ex) {
        return EngineOpResult{"setr_switch: copy to temp failed: " + std::string(ex.what()),
                              /*is_error=*/true};
    }
    // Validate the temp copy before the destructive rename (BUG14): a torn
    // source or truncated copy_file must not silently install.
    try {
        store::SqliteTreeStore temp_store(temp_path, /*read_only=*/true);
        (void)temp_store.load_tree();
    } catch (const std::runtime_error &ex) {
        if (std::string_view(ex.what()) != store::kEmptyStoreMessage) {
            std::error_code ec;
            std::filesystem::remove(temp_path, ec);
            return EngineOpResult{"setr_switch: temp copy is not a valid setr db: " +
                                      std::string(ex.what()),
                                  /*is_error=*/true};
        }
        // Empty temp is legal — matches empty source handling.
    }

    // The source is validated and the temp copy succeeded; only now perform
    // the archive copy so a refused switch OR a failed temp copy leaves no
    // side-effect archive file behind. A leftover `.switch-tmp` from an
    // archive failure is tolerated (overwrite_existing makes the next
    // attempt succeed).
    if (archive.has_value()) {
        if (const std::optional<std::string> error =
                archive_current_db(store, *archive, "setr_switch")) {
            return EngineOpResult{*error, /*is_error=*/true};
        }
    }

    // Destructive sequence: close the store, remove the sidecars FIRST and
    // rename the temp over the db LAST, so any real failure leaves the old
    // db intact for reopen. SQLite deletes the `-wal`/`-shm` files on the
    // last-connection close, so the rename is safe even for a WAL-mode
    // tracked db. An absent sidecar (clear error_code, remove returns
    // false) counts as success.
    store.close();

    if (const std::optional<std::string> error = remove_sidecars(store, "setr_switch")) {
        return EngineOpResult{*error, /*is_error=*/true};
    }
    std::error_code rename_ec;
    std::filesystem::rename(temp_path, store.db_path(), rename_ec);
    if (rename_ec) {
        // The old db is still intact: reopen it, drop the temp, and fail
        // loudly; the tree is NOT replaced.
        store.reopen();
        std::error_code temp_remove_ec;
        std::filesystem::remove(temp_path, temp_remove_ec);
        return EngineOpResult{"setr_switch: failed to replace db " + store.db_path().string() +
                                  ": " + rename_ec.message(),
                              /*is_error=*/true};
    }

    // Reopen the switched store. If this throws (std::runtime_error) it
    // propagates to the caller (-> isError); the store stays
    // closed and the server must be restarted (the old db is gone).
    reopen_store(store);

    // Adopt the pre-flight-loaded source tree and reload hierarchy state.
    tree = std::move(source_tree);
    if (worker != nullptr) {
        // HierarchyState is private — reload via worker; logs on failure.
        worker->reload_hierarchy();
    }
    // Republish the snapshot so lock-free readers see the switched tree
    // immediately (the switch is the one writer-side mutation that runs
    // outside drain_once; still under the writer-only mutation_mutex).
    if (worker != nullptr && snapshot != nullptr) {
        snapshot->store(std::make_shared<const core::Tree>(tree));
    }

    if (tree.empty()) {
        return EngineOpResult{"setr_switch complete: tree is now empty (source=" + source_path +
                                  ")",
                              /*is_error=*/false};
    }

    const ArenaTallies source_tallies = tally_arena(tree);
    std::string result = "setr_switch complete: tree switched (was nodes=" +
                         std::to_string(arena_snapshot.tallies.nodes) +
                         " leaves=" + std::to_string(arena_snapshot.tallies.leaves) +
                         " root=" + arena_snapshot.root_text + ") source=" + source_path +
                         " now nodes=" + std::to_string(source_tallies.nodes) +
                         " leaves=" + std::to_string(source_tallies.leaves) +
                         " root=" + std::to_string(tree.root());
    if (archive.has_value()) {
        result += " archived=" + *archive;
    }
    return EngineOpResult{result, /*is_error=*/false};
}

}  // namespace setr::app
