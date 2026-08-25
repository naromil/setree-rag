#include "mcp_server_tools.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "maintenance_worker.hpp"
#include "setr/core/context.hpp"
#include "setr/core/query.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/insert_leaf.hpp"
#include "setr/mcp/mcp_server.hpp"

namespace setr::app {
namespace {

// The retrieve tool's input schema — PINNED for v0 (the tools/list contract).
// `budget` carries `minimum: 1` but the dispatch layer never enforces ranges
// (minimum is advisory): the handler owns the boundary reject.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization) -- pinned schema; bad_alloc-only throw
const nlohmann::json kRetrieveInputSchema = {
    {"type", "object"},
    {"properties",
     {{"prompt", {{"type", "string"}, {"description", "The user query to retrieve context for."}}},
      {"budget",
       {{"type", "integer"},
        {"minimum", 1},
        {"description", "Context Budget in tokens — the maximum context to return. The most "
                        "relevant nodes are selected within this budget; each node is roughly "
                        "100 tokens, so budget/100 approximates the number of nodes returned. "
                        "Smaller budgets retrieve more selectively. Default: the server default "
                        "(--default-budget, built-in 4096)."}}}}},
    {"required", {"prompt"}},
    {"additionalProperties", false},
};

// The trigger_maintain tool's input schema — no parameters.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization) -- pinned schema; bad_alloc-only throw
const nlohmann::json kTriggerMaintainInputSchema = {
    {"type", "object"},
    {"properties", nlohmann::json::object()},
    {"additionalProperties", false},
};

// The insert tool's input schema — a single required atomic assertion.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization) -- pinned schema; bad_alloc-only throw
const nlohmann::json kInsertInputSchema = {
    {"type", "object"},
    {"properties",
     {{"assertion",
       {{"type", "string"}, {"description", "The atomic assertion to insert as a new leaf."}}}}},
    {"required", {"assertion"}},
    {"additionalProperties", false},
};

// The build tool's input schema. `assertions` carries `minItems: 1` but the
// dispatch layer never enforces array-length bounds (minimum is advisory): the
// handler owns the boundary reject.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization) -- pinned schema; bad_alloc-only throw
const nlohmann::json kBuildInputSchema = {
    {"type", "object"},
    {"properties",
     {{"assertions",
       {{"type", "array"},
        {"items", {{"type", "string"}}},
        {"minItems", 1},
        {"description", "The atomic assertions to build the tree from."}}}}},
    {"required", {"assertions"}},
    {"additionalProperties", false},
};

// The stats tool's input schema — no parameters.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization) -- pinned schema; bad_alloc-only throw
const nlohmann::json kStatsInputSchema = {
    {"type", "object"},
    {"properties", nlohmann::json::object()},
    {"additionalProperties", false},
};

// The reset tool's input schema — `archive_path` is optional; a blank value is
// rejected by the handler (usage error, mirroring the `--config ""` strictness).
// NOLINTNEXTLINE(bugprone-throwing-static-initialization) -- pinned schema; bad_alloc-only throw
const nlohmann::json kResetInputSchema = {
    {"type", "object"},
    {"properties", {{"archive_path", {{"type", "string"}}}}},
    {"additionalProperties", false},
};

// The setr_switch tool's input schema — `source_path` is required; `archive_path`
// is optional (a blank value is rejected by the handler, mirroring the `--config ""`
// strictness).
// NOLINTNEXTLINE(bugprone-throwing-static-initialization) -- pinned schema; bad_alloc-only throw
const nlohmann::json kSwitchInputSchema = {
    {"type", "object"},
    {"properties", {{"source_path", {{"type", "string"}}}, {"archive_path", {{"type", "string"}}}}},
    {"required", {"source_path"}},
    {"additionalProperties", false},
};

// The pinned message for any tool call that needs the Target LLM when none is
// engaged. The server deliberately boots without LLM config (retrieve works);
// trigger_maintain and build are the surfaces that need it.
constexpr const char *kTargetLlmNotConfigured =
    "TargetLLM not configured — start server with --llm-base-url";

// Blank means empty or all-whitespace (std::isspace on every char) — the same
// predicate insert_leaf and build_tree enforce internally (as invalid_argument),
// surfaced here as a tool-level isError at the boundary.
bool is_blank(std::string_view text) {
    for (const char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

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
    for (core::NodeId id = 0U; id < tree.size(); ++id) {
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
           ", components_found=" + std::to_string(pass.components_found) +
           ", components_rebuilt=" + std::to_string(pass.components_rebuilt) +
           ", components_skipped=" + std::to_string(pass.components_skipped) +
           ", nodes_re_summarized=" + std::to_string(pass.nodes_re_summarized) +
           ", errors=" + std::to_string(pass.errors);
}

// The three SQLite sidecar siblings of a db file (`-wal`, `-shm`, `-journal`).
// Reset refuses to archive onto them and removes them (first) before the db.
std::vector<std::filesystem::path> db_sidecars(const std::filesystem::path &db_path) {
    std::vector<std::filesystem::path> sidecars;
    sidecars.reserve(3);
    for (const std::string_view suffix : {"-wal", "-shm", "-journal"}) {
        sidecars.emplace_back(db_path.string() + std::string(suffix));
    }
    return sidecars;
}

// The shared reset/switch archive mechanism: validates `archive_path` against
// every boundary guard and copies the current db to it. Returns nullopt on
// success, or the full prefixed isError text on any refusal/failure. `tool`
// names the calling tool ("reset" / "setr_switch") so reset's pinned texts stay
// byte-identical while switch reuses the same guards. The copy happens BEFORE
// any destructive step (failure atomicity): a refusal or copy failure leaves
// the store open and untouched.
std::optional<std::string> archive_current_db(const store::SqliteTreeStore &store,
                                              const std::string &archive_path,
                                              std::string_view tool) {
    // Guard 1 — blank is a usage error (mirrors the `--config ""` strictness).
    if (is_blank(archive_path)) {
        return std::string(tool) + ": archive_path must not be blank";
    }
    // Guard 2 — the archive destination must not be (canonically) the db or any
    // of its sidecars (the copy would clobber the live store). The db path is
    // canonicalized once; the sidecars derive from that canonical form so every
    // comparison shares a single resolution.
    const std::filesystem::path canonical_db = std::filesystem::weakly_canonical(store.db_path());
    const std::filesystem::path dest = std::filesystem::weakly_canonical(archive_path);
    if (dest == canonical_db) {
        return std::string(tool) + ": archive_path must not be the store db file";
    }
    for (const std::filesystem::path &sidecar : db_sidecars(canonical_db)) {
        if (dest == std::filesystem::weakly_canonical(sidecar)) {
            return std::string(tool) + ": archive_path must not be a store sidecar (" +
                   sidecar.string() + ")";
        }
    }
    // Guard 3 — no clobber: the archive destination must not exist.
    if (std::filesystem::exists(dest)) {
        return std::string(tool) + ": archive_path already exists — refusing to clobber";
    }
    // Guard 4 — archiving is only supported for rollback-journal dbs; a WAL-mode
    // store's `-wal` file would carry uncheckpointed pages.
    if (store.journal_mode() == "wal") {
        return std::string(tool) + " supports rollback-journal dbs";
    }
    try {
        std::filesystem::copy_file(store.db_path(), archive_path,
                                   std::filesystem::copy_options::none);
    } catch (const std::filesystem::filesystem_error &ex) {
        return std::string(tool) + ": archive copy failed: " + std::string(ex.what());
    }
    return std::nullopt;
}

// The shared reset/switch read-only guard: a read-only store can never be reset
// or switched (its connection stays read-only across reopen and its file must be
// deleted/replaced). Returns nullopt for a writable store, or the full prefixed
// isError text ("reset requires a read-write store" / "setr_switch requires a
// read-write store").
std::optional<std::string> require_read_write_store(const store::SqliteTreeStore &store,
                                                    std::string_view tool) {
    if (store.read_only()) {
        return std::string(tool) + " requires a read-write store";
    }
    return std::nullopt;
}

// The shared reset/switch sidecar-removal loop: removes the `-wal`/`-shm`/
// `-journal` siblings of the tracked db FIRST (the db itself is removed/renamed
// LAST by the caller, so any real failure leaves the old db intact). An absent
// sidecar (clear error_code, remove returns false) counts as success. On a
// removal error the store is reopened and the full prefixed isError text is
// returned ("reset: failed to remove sidecar ..." / "setr_switch: failed to
// remove sidecar ..."); otherwise nullopt.
std::optional<std::string> remove_sidecars(store::SqliteTreeStore &store, std::string_view tool) {
    for (const std::filesystem::path &sidecar : db_sidecars(store.db_path())) {
        std::error_code remove_ec;
        std::filesystem::remove(sidecar, remove_ec);
        if (remove_ec) {
            store.reopen();
            return std::string(tool) + ": failed to remove sidecar " + sidecar.string() + ": " +
                   remove_ec.message();
        }
    }
    return std::nullopt;
}

// The shared reset/switch reopen + baseline reload: reopens the (fresh or
// switched) store and reloads the calibration baselines it carries into `calib`
// (beta/tau untouched). If the reopen throws (std::runtime_error) it propagates
// to the dispatch layer (-> isError); the store stays closed and the server must
// be restarted.
void reopen_and_reload_baselines(store::SqliteTreeStore &store, core::Calibration &calib) {
    store.reopen();
    const auto [loss_baseline, fidelity_baseline] = store.load_calibration_baselines();
    calib.loss_baseline = loss_baseline;
    calib.fidelity_baseline = fidelity_baseline;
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

void register_default_tools(
    mcp::McpServer &server, core::Tree &tree, const core::Embedder &embedder,
    core::TreeStore &store,
    const std::optional<std::reference_wrapper<const maintain::TargetLLM>> &llm,
    core::Calibration &calib, std::size_t default_budget, std::mutex &tree_mutex, float alpha_1,
    std::size_t max_concurrency, MaintenanceWorker *worker, double faithfulness_gamma) {
    server.register_tool(
        "retrieve",
        "Retrieves context for a prompt from the knowledge tree. The `budget` (in "
        "tokens) bounds how much context is returned: the most relevant nodes are "
        "selected within the budget, so a smaller budget yields a more selective "
        "(smaller) context.",
        kRetrieveInputSchema,
        [&tree, &embedder, &calib, &tree_mutex, default_budget,
         faithfulness_gamma](const nlohmann::json &arguments) -> mcp::McpToolResult {
            // Semantic checks ONLY (the dispatch layer already validated shape,
            // types, and required fields against the schema).
            const std::string prompt = arguments.at("prompt").get<std::string>();
            if (prompt.empty()) {
                return mcp::McpToolResult{"retrieve: prompt must not be empty",
                                          /*is_error=*/true};
            }

            std::size_t budget = default_budget;
            const auto budget_it = arguments.find("budget");
            if (budget_it != arguments.end()) {
                // Dispatch guarantees an integer here, but nlohmann stores values
                // above INT64_MAX as number_unsigned — the signed get() below would
                // throw json::type_error, mapping to -32603 (a server error) for
                // client input. Reject early as a tool-level isError instead.
                if (budget_it->is_number_unsigned() &&
                    budget_it->get<std::uint64_t>() >
                        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                    return mcp::McpToolResult{"retrieve: budget too large",
                                              /*is_error=*/true};
                }
                // The explicit int64 -> size_t conversion happens only after the
                // >= 1 boundary reject (satisfies -Wconversion -Wsign-conversion).
                const std::int64_t requested = budget_it->get<std::int64_t>();
                if (requested < 1) {
                    return mcp::McpToolResult{"retrieve: budget must be at least 1",
                                              /*is_error=*/true};
                }
                budget = static_cast<std::size_t>(requested);
            }

            const core::TreeCover cut = [&] {
                // The worker may be mid-drain (mutating tree/calib); lock the
                // shared tree mutex around the read so retrieve serves a
                // consistent tree + fresh medians.
                std::lock_guard<std::mutex> lock(tree_mutex);
                return core::retrieve(tree, embedder, calib, prompt, budget);
            }();
            const std::string context = core::assemble_context(cut, budget, faithfulness_gamma);
            return mcp::McpToolResult{context, /*is_error=*/false};
        });

    server.register_tool(
        "trigger_maintain", "Runs one maintenance pass over the knowledge tree.",
        kTriggerMaintainInputSchema,
        [&tree, &embedder, &store, &calib, &llm, alpha_1,
         worker](const nlohmann::json &) -> mcp::McpToolResult {
            // Guard — the LLM gate, UNCONDITIONAL: every pass requires the Target
            // LLM for summarization. The server deliberately boots without LLM
            // config (retrieve works); trigger_maintain is one of the surfaces
            // that needs it.
            if (!llm.has_value()) {
                return mcp::McpToolResult{kTargetLlmNotConfigured, /*is_error=*/true};
            }
            // With a worker wired (phase 3), request an asynchronous pass and
            // ack immediately; the worker runs it and reloads the baselines.
            if (worker != nullptr) {
                worker->request_maintain();
                return mcp::McpToolResult{"maintenance requested", /*is_error=*/false};
            }
            // Synchronous fallback (no worker — the test seam): run the pass
            // here and report its summary, exactly as before phase 3.
            // ε = α₁ · fidelity_baseline (ADR-0006 §2a), computed HERE from the
            // in-memory calib at lambda entry. calib is reloaded from the store
            // after every mutation (the handlers reload), so ε carries the
            // calibration from the last clean-state refresh (a build or a
            // component rebuild). The pass's own gates (the maintenance gate)
            // run on the SAME calib — trigger_maintain no longer refreshes
            // internally: the baseline is the stable reference from the last
            // clean state, and only a component rebuild (Phase 4) re-derives
            // it. The caller supplies the concrete baseline-scaled ε
            // (maintenance_pass contract — maintenance_pass.hpp).
            const maintain::MaintainOptions opts{.epsilon = alpha_1 * calib.fidelity_baseline};
            const maintain::MaintainPassResult pass =
                maintain::trigger_maintain(tree, embedder, llm->get(), store, calib, opts);
            // Reload the baselines the pass just persisted so subsequent retrieves
            // run against the refreshed medians.
            const auto [loss_baseline, fidelity_baseline] = store.load_calibration_baselines();
            calib.loss_baseline = loss_baseline;
            calib.fidelity_baseline = fidelity_baseline;
            return mcp::McpToolResult{describe_pass(pass), /*is_error=*/false};
        });

    server.register_tool(
        "insert", "Inserts a single atomic assertion into the knowledge tree as a new leaf.",
        kInsertInputSchema,
        [&tree, &embedder, &store, &calib, &tree_mutex,
         worker](const nlohmann::json &arguments) -> mcp::McpToolResult {
            const std::string assertion = arguments.at("assertion").get<std::string>();
            if (is_blank(assertion)) {
                return mcp::McpToolResult{"insert: assertion must not be blank",
                                          /*is_error=*/true};
            }
            // Leaf-root guard, checked under tree_mutex_ (best-effort — the
            // worker re-checks at apply time). A leaf root (the single-leaf build
            // shape) is a malformed maintenance tree: insert_leaf would throw a
            // raw logic_error at the descent. Shield the client with a friendly
            // refusal instead.
            {
                std::lock_guard<std::mutex> lock(tree_mutex);
                if (!tree.empty()) {
                    const core::Node &root_node = tree.node(tree.root());
                    if (root_node.is_leaf) {
                        return mcp::McpToolResult{
                            "insert: tree root is a leaf (id=" + std::to_string(root_node.id) +
                                ") — cannot insert below a leaf root (single-leaf build)",
                            /*is_error=*/true};
                    }
                }
            }
            // With a worker wired (phase 3), enqueue the leaf insertion and ack
            // immediately; the worker applies it (and runs a maintenance pass)
            // asynchronously and reloads the baselines.
            if (worker != nullptr) {
                worker->enqueue_insert(assertion);
                return mcp::McpToolResult{"insert queued", /*is_error=*/false};
            }
            // Synchronous fallback (no worker — the test seam): deterministic,
            // no-LLM insertion; persists inside. The insert does NOT refresh the
            // baselines (the baseline stays at the last clean-state reference),
            // so the reload after is a harmless no-op reading whatever the store
            // holds — kept so calib mirrors the store.
            std::lock_guard<std::mutex> lock(tree_mutex);
            const maintain::InsertResult result =
                maintain::insert_leaf(tree, embedder, store, assertion);
            const auto [loss_baseline, fidelity_baseline] = store.load_calibration_baselines();
            calib.loss_baseline = loss_baseline;
            calib.fidelity_baseline = fidelity_baseline;
            return mcp::McpToolResult{"inserted: id=" + std::to_string(result.new_node) +
                                          " affected_path=[" + join_ids(result.affected_path) + "]",
                                      /*is_error=*/false};
        });

    server.register_tool(
        "build", "Builds a fresh knowledge tree from atomic assertions (only into an empty store).",
        kBuildInputSchema,
        [&tree, &embedder, &store, &llm, &calib, &tree_mutex, alpha_1, max_concurrency,
         worker](const nlohmann::json &arguments) -> mcp::McpToolResult {
            // Guard 1 — the LLM gate, UNCONDITIONAL: every build call requires the
            // Target LLM for summarization (the 1-assertion shape build_tree could
            // serve without it is closed by the size guard below, not this gate).
            if (!llm.has_value()) {
                return mcp::McpToolResult{kTargetLlmNotConfigured, /*is_error=*/true};
            }
            // Guard 2 — build replaces an empty store only. Checked under
            // tree_mutex_ (best-effort — the worker re-checks at apply time).
            {
                std::lock_guard<std::mutex> lock(tree_mutex);
                if (!tree.empty()) {
                    return mcp::McpToolResult{"build: tree is not empty (" +
                                                  std::to_string(tally_arena(tree).nodes) +
                                                  " nodes) — build only replaces an empty store",
                                              /*is_error=*/true};
                }
            }
            // Guard 3 — dispatch checks required-presence and top-level types only;
            // the schema's minItems: 1 is advisory (same as retrieve's budget minimum).
            const nlohmann::json &assertions = arguments.at("assertions");
            if (assertions.empty()) {
                return mcp::McpToolResult{"build: assertions must not be empty",
                                          /*is_error=*/true};
            }
            // Guard 4 — a 1-assertion build is a dead end: the 1-leaf path yields a
            // leaf root that insert cannot grow and trigger_maintain never visits
            // (its maintenance gate is metric-only), so reject at the boundary.
            if (assertions.size() < 2) {
                return mcp::McpToolResult{"build: assertions must contain at least 2 assertions",
                                          /*is_error=*/true};
            }
            // Guard 5 — per-element type: nlohmann's type_error is NOT in the dispatch
            // allowlist and would escape as -32603 "Internal error"; reject per-index.
            for (std::size_t i = 0; i < assertions.size(); ++i) {
                if (!assertions[i].is_string()) {
                    return mcp::McpToolResult{"build: assertions[" + std::to_string(i) +
                                                  "] must be a string",
                                              /*is_error=*/true};
                }
            }
            // Guard 6 — blank entries (build_tree would throw invalid_argument).
            for (std::size_t i = 0; i < assertions.size(); ++i) {
                if (is_blank(assertions[i].get<std::string>())) {
                    return mcp::McpToolResult{"build: assertions[" + std::to_string(i) +
                                                  "] must not be blank",
                                              /*is_error=*/true};
                }
            }

            // With a worker wired (phase 3), enqueue the build and ack immediately;
            // the worker builds asynchronously (and reloads the baselines).
            if (worker != nullptr) {
                std::vector<std::string> texts;
                texts.reserve(assertions.size());
                for (const auto &item : assertions) {
                    texts.push_back(item.get<std::string>());
                }
                worker->enqueue_build(std::move(texts));
                return mcp::McpToolResult{"build queued", /*is_error=*/false};
            }

            // Synchronous fallback (no worker — the test seam): build here and
            // report the summary, exactly as before phase 3.
            std::lock_guard<std::mutex> lock(tree_mutex);
            std::vector<maintain::LeafInput> leaves;
            leaves.reserve(assertions.size());
            for (const auto &item : assertions) {
                leaves.push_back(maintain::LeafInput{item.get<std::string>()});
            }

            maintain::BuildOptions opts;
            // ε = α₁ · fidelity_baseline (ADR-0006 §2a) — the same calibration wiring
            // as trigger_maintain; max_concurrency (ADR-0015 §1) comes from the
            // server config (0 = auto = up to 256 in-flight calls per level, 1 =
            // serial, >= 2 = explicit cap). The rest of BuildOptions stays at the
            // ship defaults.
            opts.summarize.epsilon = alpha_1 * calib.fidelity_baseline;
            opts.max_concurrency = max_concurrency;

            // build_tree clusters a LOCAL arena and persists it inside via a
            // two-write sequence: (1) save_tree persists the new tree, then (2)
            // the end-of-pass refresh_baselines persists the calibration
            // baselines. If write (2) throws, the store holds the new tree with
            // stale baselines while the in-memory `tree` is NOT adopted (the
            // exception propagates before the move below) — a partial-persistence
            // window that self-heals on the next build or component rebuild
            // (which refreshes the baselines again). The exception still
            // propagates uncaught (fail fast). Adopt the arena only on success
            // (plain value move; ids stay stable, so `result.root` remains
            // valid). The build ends with a baseline refresh (the last
            // clean-state reference), so reload the freshly-persisted medians
            // into calib for subsequent retrieves.
            maintain::BuildResult result =
                maintain::build_tree(leaves, embedder, llm->get(), store, opts);
            tree = std::move(result.tree);

            const auto [loss_baseline, fidelity_baseline] = store.load_calibration_baselines();
            calib.loss_baseline = loss_baseline;
            calib.fidelity_baseline = fidelity_baseline;

            const core::Node &root_node = tree.node(result.root);
            const ArenaTallies tallies = tally_arena(tree);
            return mcp::McpToolResult{"build complete: nodes=" + std::to_string(tallies.nodes) +
                                          " leaves=" + std::to_string(tallies.leaves) +
                                          " root=" + std::to_string(result.root) +
                                          " depth=" + std::to_string(root_node.subtree_depth),
                                      /*is_error=*/false};
        });

    server.register_tool(
        "stats", "Reports structural statistics and calibration baselines for the knowledge tree.",
        kStatsInputSchema,
        [&tree, &store, &tree_mutex](const nlohmann::json &) -> mcp::McpToolResult {
            // The worker may be mid-drain (mutating tree); lock the shared tree
            // mutex around the read so stats reports a consistent tree.
            std::lock_guard<std::mutex> lock(tree_mutex);
            // load_calibration_baselines never throws: with nothing ever saved it
            // returns the (1.0, 1.0) defaults — report those gracefully.
            const auto [loss_baseline, fidelity_baseline] = store.load_calibration_baselines();
            if (tree.empty()) {
                return mcp::McpToolResult{
                    "empty tree: 0 nodes, loss_baseline=" + std::to_string(loss_baseline) +
                        ", fidelity_baseline=" + std::to_string(fidelity_baseline),
                    /*is_error=*/false};
            }
            const core::Node &root_node = tree.node(tree.root());
            const ArenaTallies tallies = tally_arena(tree);
            return mcp::McpToolResult{
                "stats: nodes=" + std::to_string(tallies.nodes) +
                    " leaves=" + std::to_string(tallies.leaves) +
                    " internal=" + std::to_string(tallies.nodes - tallies.leaves) +
                    " root=" + std::to_string(root_node.id) + " depth=" +
                    std::to_string(root_node.subtree_depth) + " root_text=" + root_node.text +
                    " max_arity=" + std::to_string(tallies.max_arity) +
                    " loss_baseline=" + std::to_string(loss_baseline) +
                    " fidelity_baseline=" + std::to_string(fidelity_baseline),
                /*is_error=*/false};
        });
}

void register_dev_tools(mcp::McpServer &server, core::Tree &tree, store::SqliteTreeStore &store,
                        core::Calibration &calib, std::mutex &tree_mutex,
                        MaintenanceWorker *worker) {
    server.register_tool(
        "reset",
        "Resets the knowledge tree: optionally archives the db, then deletes it and "
        "starts a fresh empty store.",
        kResetInputSchema,
        [&tree, &store, &calib, &tree_mutex,
         worker](const nlohmann::json &arguments) -> mcp::McpToolResult {
            // Guard 1 — a read-only store can never be reset: its connection
            // stays read-only across reopen and its file must be deleted.
            if (const std::optional<std::string> error = require_read_write_store(store, "reset")) {
                return mcp::McpToolResult{*error, /*is_error=*/true};
            }

            // Hold the shared tree mutex for the whole handler: the archive copy
            // reads the live db file, which the worker (the sole writer) mutates
            // during a drain — locking prevents a torn archive copy.
            std::lock_guard<std::mutex> lock(tree_mutex);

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
                    return mcp::McpToolResult{*error, /*is_error=*/true};
                }
                archive = archive_path;
            }

            // With a worker wired (phase 3), enqueue the reset and ack immediately;
            // the worker performs the destructive sequence asynchronously. NOTE:
            // the pre-reset snapshot tallies the synchronous path reported are
            // LOST in the async model — the worker logs instead.
            if (worker != nullptr) {
                worker->enqueue_reset();
                return mcp::McpToolResult{"reset queued", /*is_error=*/false};
            }

            // Synchronous fallback (no worker — the test seam): perform the whole
            // reset here, exactly as before phase 3.

            // Snapshot the pre-reset arena BEFORE any mutation so the result text
            // reports what was cleared (nodes/leaves/root).
            const ArenaSnapshot snapshot = snapshot_arena(tree);
            const bool was_empty = tree.empty();

            // Destructive sequence: close, then remove the sidecars FIRST and the
            // db LAST, so any real failure leaves the old db intact for reopen.
            // An absent sidecar (clear error_code, remove returns false) counts
            // as success.
            store.close();

            if (const std::optional<std::string> error = remove_sidecars(store, "reset")) {
                return mcp::McpToolResult{*error, /*is_error=*/true};
            }
            std::error_code db_remove_ec;
            std::filesystem::remove(store.db_path(), db_remove_ec);
            if (db_remove_ec) {
                store.reopen();
                return mcp::McpToolResult{"reset: failed to remove db " + store.db_path().string() +
                                              ": " + db_remove_ec.message(),
                                          /*is_error=*/true};
            }

            // Reopen a fresh empty store. If this throws (std::runtime_error) it
            // propagates to the dispatch layer (-> isError); the store stays
            // closed and the server must be restarted (the old db is gone).
            reopen_and_reload_baselines(store, calib);

            tree = core::Tree{};

            if (was_empty) {
                return mcp::McpToolResult{"reset complete: tree was already empty",
                                          /*is_error=*/false};
            }

            std::string result = "reset complete: tree cleared (was nodes=" +
                                 std::to_string(snapshot.tallies.nodes) +
                                 " leaves=" + std::to_string(snapshot.tallies.leaves) +
                                 " root=" + snapshot.root_text + ")";
            if (archive.has_value()) {
                result += " archived=" + *archive;
            }
            result +=
                " store is empty (0 nodes, loss_baseline=" + std::to_string(calib.loss_baseline) +
                ", fidelity_baseline=" + std::to_string(calib.fidelity_baseline) + ")";
            return mcp::McpToolResult{result, /*is_error=*/false};
        });

    server.register_tool(
        "setr_switch",
        "Hot-switches the tracked database: copies another setr db file's state into "
        "the file this server tracks (existing tracked data is lost; the server keeps "
        "tracking the same file path).",
        kSwitchInputSchema,
        [&tree, &store, &calib, &tree_mutex,
         worker](const nlohmann::json &arguments) -> mcp::McpToolResult {
            // Guard 1 — a read-only store can never be switched: its connection
            // stays read-only across reopen and its file must be replaced.
            if (const std::optional<std::string> error =
                    require_read_write_store(store, "setr_switch")) {
                return mcp::McpToolResult{*error, /*is_error=*/true};
            }

            const std::string source_path = arguments.at("source_path").get<std::string>();
            // Guard 2 — blank is a usage error (mirrors the `--config ""` strictness).
            if (is_blank(source_path)) {
                return mcp::McpToolResult{"setr_switch: source_path must not be blank",
                                          /*is_error=*/true};
            }
            // Guard 3 — the source must be a regular file (a missing path, directory,
            // or special file cannot be a setr db).
            std::error_code source_ec;
            if (!std::filesystem::is_regular_file(source_path, source_ec) || source_ec) {
                return mcp::McpToolResult{"setr_switch: source_path is not a regular file",
                                          /*is_error=*/true};
            }
            // Guard 4 — no self-clobber: the source must not be (canonically) the
            // tracked db or any of its sidecars (the switch would copy the live
            // store onto itself). The db path is canonicalized once; the sidecars
            // derive from that canonical form so every comparison shares a single
            // resolution.
            const std::filesystem::path canonical_db =
                std::filesystem::weakly_canonical(store.db_path());
            const std::filesystem::path canonical_source =
                std::filesystem::weakly_canonical(source_path);
            if (canonical_source == canonical_db) {
                return mcp::McpToolResult{
                    "setr_switch: source_path must not be the tracked db file",
                    /*is_error=*/true};
            }
            for (const std::filesystem::path &sidecar : db_sidecars(canonical_db)) {
                if (canonical_source == std::filesystem::weakly_canonical(sidecar)) {
                    return mcp::McpToolResult{
                        "setr_switch: source_path must not be a tracked db sidecar (" +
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
                    return mcp::McpToolResult{
                        "setr_switch: archive_path must not be the source db file",
                        /*is_error=*/true};
                }
                archive = archive_path;
            }

            // setr_switch must NOT race the worker (the sole writer to the tree):
            // acquire the shared tree mutex for the whole switch and require the
            // worker to be idle (queue empty AND not mid-drain). Acquiring
            // tree_mutex_ already blocks until any in-flight drain completes; the
            // is_idle() check additionally refuses a switch while mutations are
            // queued but not yet drained. If the worker is busy, fail loudly and
            // let the client retry.
            std::lock_guard<std::mutex> lock(tree_mutex);
            if (worker != nullptr && !worker->is_idle()) {
                return mcp::McpToolResult{"setr_switch: worker busy, retry later",
                                          /*is_error=*/true};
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
                return mcp::McpToolResult{"setr_switch: source is not a valid setr db: " +
                                              std::string(ex.what()),
                                          /*is_error=*/true};
            }
            if (source_journal_mode == "wal") {
                return mcp::McpToolResult{"setr_switch supports rollback-journal source dbs",
                                          /*is_error=*/true};
            }
            core::Tree source_tree;
            try {
                source_tree = source_store.load_tree();
            } catch (const std::runtime_error &ex) {
                if (std::string_view(ex.what()) != store::kEmptyStoreMessage) {
                    return mcp::McpToolResult{"setr_switch: source is not a valid setr db: " +
                                                  std::string(ex.what()),
                                              /*is_error=*/true};
                }
                // An empty source: source_tree stays the empty arena.
            }

            // Snapshot the pre-switch tallies BEFORE any mutation so the result
            // text reports what was replaced.
            const ArenaSnapshot snapshot = snapshot_arena(tree);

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
                return mcp::McpToolResult{"setr_switch: copy to temp failed: " +
                                              std::string(ex.what()),
                                          /*is_error=*/true};
            }

            // The source is validated and the temp copy succeeded; only now perform
            // the archive copy so a refused switch OR a failed temp copy leaves no
            // side-effect archive file behind. A leftover `.switch-tmp` from an
            // archive failure is tolerated (overwrite_existing makes the next
            // attempt succeed).
            if (archive.has_value()) {
                if (const std::optional<std::string> error =
                        archive_current_db(store, *archive, "setr_switch")) {
                    return mcp::McpToolResult{*error, /*is_error=*/true};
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
                return mcp::McpToolResult{*error, /*is_error=*/true};
            }
            std::error_code rename_ec;
            std::filesystem::rename(temp_path, store.db_path(), rename_ec);
            if (rename_ec) {
                // The old db is still intact: reopen it, drop the temp, and fail
                // loudly; the tree is NOT replaced.
                store.reopen();
                std::error_code temp_remove_ec;
                std::filesystem::remove(temp_path, temp_remove_ec);
                return mcp::McpToolResult{"setr_switch: failed to replace db " +
                                              store.db_path().string() + ": " + rename_ec.message(),
                                          /*is_error=*/true};
            }

            // Reopen the switched store. If this throws (std::runtime_error) it
            // propagates to the dispatch layer (-> isError); the store stays
            // closed and the server must be restarted (the old db is gone).
            reopen_and_reload_baselines(store, calib);

            // Adopt the pre-flight-loaded source tree and reload the baselines the
            // switched db carries; beta/tau are untouched.
            tree = std::move(source_tree);

            if (tree.empty()) {
                return mcp::McpToolResult{
                    "setr_switch complete: tree is now empty (source=" + source_path + ")",
                    /*is_error=*/false};
            }

            const ArenaTallies source_tallies = tally_arena(tree);
            std::string result = "setr_switch complete: tree switched (was nodes=" +
                                 std::to_string(snapshot.tallies.nodes) +
                                 " leaves=" + std::to_string(snapshot.tallies.leaves) +
                                 " root=" + snapshot.root_text + ") source=" + source_path +
                                 " now nodes=" + std::to_string(source_tallies.nodes) +
                                 " leaves=" + std::to_string(source_tallies.leaves) +
                                 " root=" + std::to_string(tree.root()) +
                                 " loss_baseline=" + std::to_string(calib.loss_baseline) +
                                 " fidelity_baseline=" + std::to_string(calib.fidelity_baseline);
            if (archive.has_value()) {
                result += " archived=" + *archive;
            }
            return mcp::McpToolResult{result, /*is_error=*/false};
        });
}

}  // namespace setr::app
