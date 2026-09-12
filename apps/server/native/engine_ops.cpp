#include "engine_ops.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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
#include "setr/core/context.hpp"
#include "setr/core/query.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/insert_leaf.hpp"
#include "setr/maintain/maintenance_pass.hpp"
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

// The reset/switch reopen: reopens the (fresh or switched) store. If the reopen
// throws (std::runtime_error) it propagates to the caller (-> isError); the
// store stays closed and the server must be restarted.
void reopen_store(store::SqliteTreeStore &store) {
    store.reopen();
}

// The pre-mutation arena snapshot the reset and switch messages report: the
// tallies (nodes/leaves) and the root id as text ("" for an empty arena).
struct ArenaSnapshot {
    ArenaTallies tallies;
    std::string root_text;
};

ArenaSnapshot snapshot_arena(const core::Tree &tree) {
    return {tally_arena(tree), tree.empty() ? std::string() : std::to_string(tree.root())};
}

// Publishes the mutated tree as the reader snapshot at the END of a run, AFTER
// the pass and persistence, so readers see a fully-consistent tree. A failed
// copy — a bad_alloc on a large arena — logs and keeps the previous snapshot: a
// publish failure must never escape the run and take the engine down.
void publish_snapshot(std::atomic<std::shared_ptr<const core::Tree>> &snapshot,
                      const core::Tree &tree) {
    try {
        snapshot.store(std::make_shared<const core::Tree>(tree));
    } catch (const std::exception &e) {
        std::fprintf(stderr, "maintenance: snapshot publish failed: %s\n", e.what());
    }
}

// Reloads the oracle for `tree` in the given id space, degrading to an empty
// oracle on a throw.
//
// POLICY (deliberate, and the reason this catch is broader than the store's
// philosophy): the STORE throws on a caller/space contradiction because that is
// a bug the caller must fix; the ENGINE catches it and degrades to an empty
// oracle because an engine that died here would take the whole server with it,
// and the degraded outcome is safe and self-correcting — no oracle means the
// next pass full-rebuilds and rewrites the table. Both call sites are correct by
// construction (the build reloads the arena build_tree just wrote, the switch
// reloads the arena load_tree just produced), so the degrade path is expected to
// be unreachable rather than routine; it exists so that being wrong is
// survivable.
void reload_oracle(store::SqliteTreeStore &store, const core::Tree &tree,
                   store::OracleIdSpace space, core::HierarchyState &hierarchy) {
    try {
        hierarchy = store.load_hierarchy_state(tree, space);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "engine: failed to reload hierarchy: %s\n", e.what());
        hierarchy = core::HierarchyState{};
    } catch (...) {
        std::fprintf(stderr, "engine: failed to reload hierarchy: unknown\n");
        hierarchy = core::HierarchyState{};
    }
}

}  // namespace

EngineOpResult op_retrieve(const core::Embedder &embedder, const core::Calibration &calib,
                           std::size_t default_budget,
                           const std::atomic<std::shared_ptr<const core::Tree>> &snapshot,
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

    // The lock-free reader path: serve the latest published snapshot (a const
    // tree copy). A reader takes no lock, so it is never queued behind a pass;
    // it sees a fully-consistent tree because the pass publishes only at its end.
    const std::shared_ptr<const core::Tree> snap = snapshot.load();
    const core::TreeCover cut = core::retrieve(*snap, embedder, calib, prompt, budget);
    const std::string context = core::assemble_context(cut, budget);
    return EngineOpResult{context, /*is_error=*/false};
}

EngineOpResult op_trigger_maintain(MaintenanceState &state, const std::optional<LLMRef> &llm,
                                   const nlohmann::json &) {
    // Guard — the LLM gate, UNCONDITIONAL: every pass requires the Target
    // LLM for summarization. The engine deliberately boots without LLM
    // config (retrieve works); trigger_maintain is one of the surfaces
    // that needs it.
    if (!llm.has_value()) {
        return EngineOpResult{kTargetLlmNotConfigured, /*is_error=*/true};
    }
    // Record the request; the next maintenance_run serves it. The flag is
    // written under the queue mutex, which the run also takes to read-and-clear
    // it, so the two threads never race it (an ack still only waits for that
    // O(1) critical section, never for a pass).
    {
        std::lock_guard<std::mutex> lock(state.queue_mutex);
        state.maintain_requested = true;
    }
    return EngineOpResult{"maintenance requested", /*is_error=*/false};
}

EngineOpResult op_insert(MaintenanceState &state, const nlohmann::json &arguments) {
    const std::string assertion = arguments.at("assertion").get<std::string>();
    if (is_blank(assertion)) {
        return EngineOpResult{"insert: assertion must not be blank", /*is_error=*/true};
    }
    // Enqueue and ack immediately: the queue mutex is the only lock an
    // interaction op ever takes, so an insert ack never waits for a pass. A
    // legacy leaf-root tree is wrapped into an internal frame by insert_leaf at
    // apply time (ADR-0024), so there is no refusal to pre-check.
    {
        std::lock_guard<std::mutex> lock(state.queue_mutex);
        state.queue.emplace_back(InsertMutation{assertion});
    }
    return EngineOpResult{"insert queued", /*is_error=*/false};
}

EngineOpResult op_build(MaintenanceState &state,
                        const std::atomic<std::shared_ptr<const core::Tree>> &snapshot,
                        const std::optional<LLMRef> &llm, const nlohmann::json &arguments) {
    // Guard 1 — the LLM gate, UNCONDITIONAL: every build call requires the
    // Target LLM for summarization (the 1-assertion shape build_tree could
    // serve without it is closed by the size guard below, not this gate).
    if (!llm.has_value()) {
        return EngineOpResult{kTargetLlmNotConfigured, /*is_error=*/true};
    }
    // Guard 2 — build replaces an empty store only. The guard reads the
    // published snapshot (lock-free); the run re-checks the live tree at apply
    // time, so a build queued behind another mutation cannot slip through.
    std::size_t occupied_nodes = 0;
    {
        const std::shared_ptr<const core::Tree> snap = snapshot.load();
        occupied_nodes = snap->empty() ? 0 : tally_arena(*snap).nodes;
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
    std::vector<std::string> texts;
    texts.reserve(assertions.size());
    for (const auto &item : assertions) {
        texts.push_back(item.get<std::string>());
    }
    {
        std::lock_guard<std::mutex> lock(state.queue_mutex);
        state.queue.emplace_back(BuildMutation{std::move(texts)});
    }
    return EngineOpResult{"build queued", /*is_error=*/false};
}

EngineOpResult op_stats(const std::atomic<std::shared_ptr<const core::Tree>> &snapshot,
                        const nlohmann::json &) {
    // Lock-free reader path: tally the latest published snapshot.
    const std::shared_ptr<const core::Tree> snap = snapshot.load();
    if (snap->empty()) {
        return EngineOpResult{"empty tree: 0 nodes", /*is_error=*/false};
    }
    const core::Node &root_node = snap->node(snap->root());
    const ArenaTallies tallies = tally_arena(*snap);
    return EngineOpResult{"stats: nodes=" + std::to_string(tallies.nodes) +
                              " leaves=" + std::to_string(tallies.leaves) +
                              " internal=" + std::to_string(tallies.nodes - tallies.leaves) +
                              " root=" + std::to_string(root_node.id) +
                              " depth=" + std::to_string(root_node.subtree_depth) + " root_text=" +
                              root_node.text + " max_arity=" + std::to_string(tallies.max_arity),
                          /*is_error=*/false};
}

EngineOpResult op_reset(MaintenanceState &state, store::SqliteTreeStore &store,
                        const nlohmann::json &arguments) {
    // ONLY the filesystem-safe argument checks run here (blank, canonical
    // self/sidecar, exists); the db-dependent guards (read-only store, WAL
    // journal mode), the archive copy and the destructive sequence run at apply
    // time inside maintenance_run, while it owns the store connection and the
    // writer-only lock — those rejections surface in the run's failures. The ack
    // here is "reset queued".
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
    {
        std::lock_guard<std::mutex> lock(state.queue_mutex);
        state.queue.emplace_back(ResetMutation{std::move(archive)});
    }
    return EngineOpResult{"reset queued", /*is_error=*/false};
}

EngineOpResult op_setr_switch(core::Tree &tree, store::SqliteTreeStore &store,
                              std::mutex &mutation_mutex, MaintenanceState &state,
                              std::atomic<std::shared_ptr<const core::Tree>> &snapshot,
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

    // setr_switch must not race a run (the only writer to the tree): take the
    // WRITER-ONLY mutation_mutex with try_lock — never block — and refuse a
    // switch while mutations are queued but not yet drained. A blocking switch
    // would stall the interaction thread for the pass's whole duration, which is
    // exactly what the two-thread split exists to prevent; busy is a loud,
    // retryable refusal instead.
    std::unique_lock<std::mutex> lock(mutation_mutex, std::try_to_lock);
    if (!lock.owns_lock() || !state.queue_empty()) {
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
        reopen_store(store);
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

    // Adopt the pre-flight-loaded source tree and reload the oracle for it:
    // `tree` is a load_tree image of the NEW store, so the oracle is read in the
    // LoadedTree id space (see OracleIdSpace).
    tree = std::move(source_tree);
    reload_oracle(store, tree, store::OracleIdSpace::LoadedTree, state.hierarchy);
    // Republish the snapshot so lock-free readers see the switched tree
    // immediately (the switch is the one mutation that runs outside
    // maintenance_run; it holds the writer-only mutation_mutex).
    publish_snapshot(snapshot, tree);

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

EngineOpResult op_maintenance_run(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                                  store::SqliteTreeStore &store, const core::Calibration &calib,
                                  std::mutex &mutation_mutex, MaintenanceState &state,
                                  std::atomic<std::shared_ptr<const core::Tree>> &snapshot,
                                  const std::optional<LLMRef> &llm, const MaintenanceKnobs &knobs,
                                  const nlohmann::json &) {
    // The writer-only lock for the WHOLE run. Taking it is what setr_switch's
    // try_lock detects; readers never take it (they serve the published
    // snapshot), so the run's duration never reaches the interaction path.
    std::lock_guard<std::mutex> lock(mutation_mutex);

    // Pop the whole queue (FIFO) and exchange the pending-request flag under the
    // queue mutex: interaction ops only ever wait for this O(1) critical
    // section, never for the pass. A request that arrives DURING the run is not
    // lost — it is served by the next run, exactly like a mutation enqueued
    // after this pop.
    std::deque<Mutation> mutations;
    bool maintain_was_requested = false;
    {
        std::lock_guard<std::mutex> queue_lock(state.queue_mutex);
        mutations.swap(state.queue);
        maintain_was_requested = state.maintain_requested;
        state.maintain_requested = false;
    }

    // TWO channels, because the host renders them differently: `messages` is the
    // PROGRESS/SUCCESS channel (the applied-mutation lines, printed as-is) and
    // `failures` is the DIAGNOSTIC channel (the four catch-path lines, warned on).
    // One array made a successful insert print as "setr-server: warning: inserted:
    // …" on the TS side, which reads as an error for a mutation that worked.
    std::vector<std::string> messages;
    std::vector<std::string> failures;
    std::size_t insert_applied = 0;
    bool build_applied = false;
    bool reset_applied = false;

    // Per-mutation isolation: a mutation that throws leaves the tree in its own
    // partial state, is reported as ONE failure line, and does not stop the run —
    // the remaining mutations (and the pass) still run.
    for (Mutation &mutation : mutations) {
        if (std::holds_alternative<InsertMutation>(mutation)) {
            InsertMutation &insert = std::get<InsertMutation>(mutation);
            try {
                const maintain::InsertResult result =
                    maintain::insert_leaf(tree, embedder, store, insert.assertion);
                messages.push_back("inserted: id=" + std::to_string(result.new_node) +
                                   " affected_path=[" + join_ids(result.affected_path) + "]");
                ++insert_applied;
            } catch (const std::exception &e) {
                failures.push_back(std::string("maintenance: insert failed: ") + e.what());
            }
        } else if (std::holds_alternative<ResetMutation>(mutation)) {
            ResetMutation &reset = std::get<ResetMutation>(mutation);
            try {
                // Full guards at apply time (the reset op enqueues after only
                // filesystem-safe checks): the read-only and WAL journal-mode
                // guards are db access and must run here, while the run owns the
                // store connection. The archive copy happens BEFORE any
                // destructive step — on any refusal or copy failure the reset
                // mutation is aborted with the tree untouched.
                if (const std::optional<std::string> error =
                        require_read_write_store(store, "reset")) {
                    throw std::runtime_error(*error);
                }
                if (reset.archive_path.has_value()) {
                    if (const std::optional<std::string> error =
                            archive_current_db(store, *reset.archive_path, "reset")) {
                        throw std::runtime_error(*error);
                    }
                }
                // Snapshot the pre-reset arena BEFORE any mutation so the message
                // reports what was cleared (nodes/leaves/root).
                const ArenaSnapshot arena_snapshot = snapshot_arena(tree);
                const bool was_empty = tree.empty();
                store.close();
                if (const std::optional<std::string> error = remove_sidecars(store, "reset")) {
                    throw std::runtime_error(*error);
                }
                std::error_code db_remove_ec;
                std::filesystem::remove(store.db_path(), db_remove_ec);
                if (db_remove_ec) {
                    reopen_store(store);
                    throw std::runtime_error("reset: failed to remove db " +
                                             store.db_path().string() + ": " +
                                             db_remove_ec.message());
                }
                reopen_store(store);
                tree = core::Tree{};
                state.hierarchy = core::HierarchyState{};
                state.levels_rebuilt = 0;
                state.parents_created = 0;
                state.wrappers_created = 0;
                state.empty_nodes = 0;
                state.reused_nodes = 0;
                state.nodes_re_summarized = 0;
                state.errors = 0;
                build_applied = false;
                reset_applied = true;
                if (was_empty) {
                    messages.push_back("reset complete: tree was already empty");
                } else {
                    std::string text = "reset complete: tree cleared (was nodes=" +
                                       std::to_string(arena_snapshot.tallies.nodes) +
                                       " leaves=" + std::to_string(arena_snapshot.tallies.leaves) +
                                       " root=" + arena_snapshot.root_text + ")";
                    if (reset.archive_path.has_value()) {
                        text += " archived=" + *reset.archive_path;
                    }
                    text += " store is empty (0 nodes)";
                    messages.push_back(std::move(text));
                }
            } catch (const std::exception &e) {
                failures.push_back(std::string("maintenance: reset failed: ") + e.what());
            }
        } else {
            BuildMutation &build = std::get<BuildMutation>(mutation);
            try {
                if (!llm.has_value()) {
                    throw std::logic_error("build mutation requires a configured TargetLLM");
                }
                if (!tree.empty()) {
                    throw std::logic_error(
                        "build mutation skipped — tree is not empty at apply time");
                }
                std::vector<maintain::LeafInput> leaves;
                leaves.reserve(build.assertions.size());
                for (std::string &text : build.assertions) {
                    leaves.push_back(maintain::LeafInput{std::move(text)});
                }
                maintain::BuildOptions opts;
                opts.resolution = knobs.resolution;
                opts.k_neighbors = knobs.k_neighbors;
                opts.summarize.epsilon = knobs.epsilon;
                opts.max_concurrency = knobs.max_concurrency;
                maintain::BuildResult result =
                    maintain::build_tree(leaves, embedder, llm->get(), store, opts);
                const core::NodeId root = result.root;
                tree = std::move(result.tree);
                // Reload hierarchy after build (build_tree already persisted it).
                // `tree` is the arena build_tree just wrote, so the stored ids
                // ARE its ids: SavedArena (the report for a load_tree image — a
                // LoadedTree claim — would also hold here, since the fresh arena
                // is dense, but the truthful statement is this one).
                reload_oracle(store, tree, store::OracleIdSpace::SavedArena, state.hierarchy);
                build_applied = true;
                const core::Node &root_node = tree.node(root);
                const ArenaTallies tallies = tally_arena(tree);
                messages.push_back("build complete: nodes=" + std::to_string(tallies.nodes) +
                                   " leaves=" + std::to_string(tallies.leaves) +
                                   " root=" + std::to_string(root) +
                                   " depth=" + std::to_string(root_node.subtree_depth));
            } catch (const std::exception &e) {
                failures.push_back(std::string("maintenance: build failed: ") + e.what());
            }
        }
    }

    // Publishing a snapshot means deep-copying the whole arena (nodes, text,
    // embeddings, fidelity), so it happens only when the run actually changed
    // the tree: an applied insert/build/reset, or a pass that rebuilt levels or
    // re-summarized nodes. A run that only took the maintenance clean skip
    // (levels_rebuilt == 0, nothing re-summarized) leaves the arena
    // byte-identical, and skipping the publish is safe because the previous
    // snapshot IS the current tree.
    bool mutated = insert_applied > 0 || build_applied || reset_applied;
    bool maintain_ran = false;
    std::string summary;
    if (llm.has_value() && (insert_applied > 0 || build_applied || maintain_was_requested)) {
        maintain_ran = true;
        try {
            maintain::MaintainOptions opts;
            opts.epsilon = knobs.epsilon;
            opts.faithfulness_threshold = knobs.faithfulness_threshold;
            opts.resolution = knobs.resolution;
            opts.k_neighbors = knobs.k_neighbors;
            opts.max_concurrency = knobs.max_concurrency;
            const maintain::MaintainPassResult pass = maintain::run_maintenance_pass(
                tree, embedder, llm->get(), store, state.hierarchy, calib, opts);
            mutated = mutated || pass.levels_rebuilt > 0 || pass.nodes_re_summarized > 0;
            state.levels_rebuilt += pass.levels_rebuilt;
            state.parents_created += pass.parents_created;
            state.wrappers_created += pass.wrappers_created;
            state.empty_nodes += pass.empty_nodes;
            state.reused_nodes += pass.reused_nodes;
            state.nodes_re_summarized += pass.nodes_re_summarized;
            state.errors += pass.errors;
            summary = describe_pass(pass);
        } catch (const std::exception &e) {
            // The pass threw mid-way: structural changes may already have landed
            // on the tree, so publish conservatively.
            mutated = true;
            failures.push_back(std::string("maintenance pass failed: ") + e.what());
        }
    }

    if (mutated) {
        publish_snapshot(snapshot, tree);
    }

    const nlohmann::json payload{{"applied",
                                  {{"insert", insert_applied},
                                   {"build", static_cast<std::size_t>(build_applied ? 1 : 0)},
                                   {"reset", static_cast<std::size_t>(reset_applied ? 1 : 0)}}},
                                 {"mutated", mutated},
                                 {"maintain", maintain_ran},
                                 {"messages", messages},
                                 {"failures", failures},
                                 {"pass",
                                  {{"levels_rebuilt", state.levels_rebuilt},
                                   {"parents_created", state.parents_created},
                                   {"wrappers_created", state.wrappers_created},
                                   {"empty_nodes", state.empty_nodes},
                                   {"reused_nodes", state.reused_nodes},
                                   {"nodes_re_summarized", state.nodes_re_summarized},
                                   {"errors", state.errors}}}};
    return EngineOpResult{std::move(summary), /*is_error=*/false, payload};
}

}  // namespace setr::app
