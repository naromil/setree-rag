#include "mcp_server_tools.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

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

// The arena hands out contiguous ids 0..N-1 (Tree::add_node) but Tree exposes no
// size(); probe ids until node() throws out_of_range (its documented contract for
// an out-of-bounds id). One pass yields the tallies stats reports and the build
// guard's refusal count.
struct ArenaTallies {
    std::size_t nodes{0};
    std::size_t leaves{0};
    std::size_t max_arity{0};
};

ArenaTallies tally_arena(const core::Tree &tree) {
    ArenaTallies tallies;
    for (core::NodeId id = 0U;; ++id) {
        try {
            const core::Node &node = tree.node(id);
            ++tallies.nodes;
            tallies.leaves += node.is_leaf ? 1U : 0U;
            tallies.max_arity = std::max(tallies.max_arity, node.child_ids.size());
        } catch (const std::out_of_range &) {
            return tallies;
        }
    }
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
           ", flattened=" + std::to_string(pass.flattened) +
           ", regrouped=" + std::to_string(pass.regrouped) +
           ", deferred=" + std::to_string(pass.deferred) +
           ", truncated=" + std::to_string(pass.truncated) +
           ", errors=" + std::to_string(pass.errors) +
           ", restructure_pending=" + (pass.restructure_pending ? "true" : "false");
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

}  // namespace

void register_default_tools(
    mcp::McpServer &server, core::Tree &tree, const core::Embedder &embedder,
    core::TreeStore &store,
    const std::optional<std::reference_wrapper<const maintain::TargetLLM>> &llm,
    core::Calibration &calib, std::size_t default_budget, float alpha_1,
    std::size_t max_concurrency) {
    server.register_tool(
        "retrieve",
        "Retrieves context for a prompt from the knowledge tree. The `budget` (in "
        "tokens) bounds how much context is returned: the most relevant nodes are "
        "selected within the budget, so a smaller budget yields a more selective "
        "(smaller) context.",
        kRetrieveInputSchema,
        [&tree, &embedder, &calib,
         default_budget](const nlohmann::json &arguments) -> mcp::McpToolResult {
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

            const core::TreeCover cut = core::retrieve(tree, embedder, calib, prompt, budget);
            const std::string context = core::assemble_context(cut, budget);
            return mcp::McpToolResult{context, /*is_error=*/false};
        });

    server.register_tool(
        "trigger_maintain", "Runs one maintenance pass over the knowledge tree.",
        kTriggerMaintainInputSchema,
        [&tree, &embedder, &store, &calib, &llm,
         alpha_1](const nlohmann::json &) -> mcp::McpToolResult {
            if (!llm.has_value()) {
                return mcp::McpToolResult{kTargetLlmNotConfigured, /*is_error=*/true};
            }
            // ε = α₁ · fidelity_baseline (ADR-0006 §2a), computed HERE from the
            // in-memory calib at lambda entry. ≤1 pass lag, KEPT deliberately:
            // trigger_maintain refreshes the baselines internally FIRST — the
            // pass's own gates (needs_maintenance) run on the fresh medians,
            // while ε carries the calibration from the PREVIOUS reload. Pass-1
            // after boot: a fresh-DB boot gates at ε from the store-default
            // baselines, a stale-DB boot at ε from the last walk's medians. The
            // caller supplies the concrete baseline-scaled ε (maintain_subtree
            // contract — maintain_subtree.hpp).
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
        [&tree, &embedder, &store](const nlohmann::json &arguments) -> mcp::McpToolResult {
            const std::string assertion = arguments.at("assertion").get<std::string>();
            if (is_blank(assertion)) {
                return mcp::McpToolResult{"insert: assertion must not be blank",
                                          /*is_error=*/true};
            }
            // A leaf root (the single-leaf build shape) is a malformed maintenance
            // tree: insert_leaf would throw a raw logic_error at the descent. Shield
            // the client with a friendly refusal instead.
            if (!tree.empty()) {
                const core::Node &root_node = tree.node(tree.root());
                if (root_node.is_leaf) {
                    return mcp::McpToolResult{
                        "insert: tree root is a leaf (id=" + std::to_string(root_node.id) +
                            ") — cannot insert below a leaf root (single-leaf build)",
                        /*is_error=*/true};
                }
            }
            // Deterministic, no-LLM insertion; persists inside.
            const maintain::InsertResult result =
                maintain::insert_leaf(tree, embedder, store, assertion);
            return mcp::McpToolResult{"inserted: id=" + std::to_string(result.new_node) +
                                          " affected_path=[" + join_ids(result.affected_path) + "]",
                                      /*is_error=*/false};
        });

    server.register_tool(
        "build", "Builds a fresh knowledge tree from atomic assertions (only into an empty store).",
        kBuildInputSchema,
        [&tree, &embedder, &store, &llm, &calib, alpha_1,
         max_concurrency](const nlohmann::json &arguments) -> mcp::McpToolResult {
            // Guard 1 — the LLM gate, UNCONDITIONAL: every build call requires the
            // Target LLM for summarization (the 1-assertion shape build_tree could
            // serve without it is closed by the size guard below, not this gate).
            if (!llm.has_value()) {
                return mcp::McpToolResult{kTargetLlmNotConfigured, /*is_error=*/true};
            }
            // Guard 2 — build replaces an empty store only.
            if (!tree.empty()) {
                return mcp::McpToolResult{"build: tree is not empty (" +
                                              std::to_string(tally_arena(tree).nodes) +
                                              " nodes) — build only replaces an empty store",
                                          /*is_error=*/true};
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
            // (its needs_maintenance gate is metric-only), so reject at the boundary.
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

            // build_tree clusters a LOCAL arena and persists it inside; on any throw
            // neither `tree` nor `store` is touched. Adopt the arena only on success
            // (plain value move; ids stay stable, so `result.root` remains valid).
            maintain::BuildResult result =
                maintain::build_tree(leaves, embedder, llm->get(), store, opts);
            tree = std::move(result.tree);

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
        kStatsInputSchema, [&tree, &store](const nlohmann::json &) -> mcp::McpToolResult {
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

void register_reset_tool(mcp::McpServer &server, core::Tree &tree, store::SqliteTreeStore &store,
                         core::Calibration &calib) {
    server.register_tool(
        "reset",
        "Resets the knowledge tree: optionally archives the db, then deletes it and "
        "starts a fresh empty store.",
        kResetInputSchema,
        [&tree, &store, &calib](const nlohmann::json &arguments) -> mcp::McpToolResult {
            // Guard 1 — a read-only store can never be reset: its connection
            // stays read-only across reopen and its file must be deleted.
            if (store.read_only()) {
                return mcp::McpToolResult{"reset requires a read-write store",
                                          /*is_error=*/true};
            }

            // archive_path is optional; when present it must pass every boundary
            // guard below. The destination is client-controlled and the copy is
            // a filesystem write — this is a trusted/admin surface.
            std::optional<std::string> archive;
            const auto archive_it = arguments.find("archive_path");
            if (archive_it != arguments.end()) {
                const std::string archive_path = archive_it->get<std::string>();
                // Guard 2 — blank is a usage error (mirrors the `--config ""`
                // strictness in main.cpp).
                if (is_blank(archive_path)) {
                    return mcp::McpToolResult{"reset: archive_path must not be blank",
                                              /*is_error=*/true};
                }
                // Guard 3 — the archive destination must not be (canonically) the
                // db or any of its sidecars (the copy would clobber the live store).
                // The db path is canonicalized once; the sidecars derive from that
                // canonical form so every comparison shares a single resolution.
                const auto canonical_db = std::filesystem::weakly_canonical(store.db_path());
                const std::filesystem::path dest = std::filesystem::weakly_canonical(archive_path);
                if (dest == canonical_db) {
                    return mcp::McpToolResult{"reset: archive_path must not be the store db file",
                                              /*is_error=*/true};
                }
                for (const std::filesystem::path &sidecar : db_sidecars(canonical_db)) {
                    if (dest == std::filesystem::weakly_canonical(sidecar)) {
                        return mcp::McpToolResult{
                            "reset: archive_path must not be a store sidecar (" + sidecar.string() +
                                ")",
                            /*is_error=*/true};
                    }
                }
                // Guard 4 — no clobber: the archive destination must not exist.
                if (std::filesystem::exists(dest)) {
                    return mcp::McpToolResult{
                        "reset: archive_path already exists — refusing to clobber",
                        /*is_error=*/true};
                }
                archive = archive_path;
            }

            // Snapshot the pre-reset arena BEFORE any mutation so the result text
            // reports what was cleared (nodes/leaves/root).
            const ArenaTallies tallies = tally_arena(tree);
            const bool was_empty = tree.empty();
            const std::string root_text = was_empty ? std::string() : std::to_string(tree.root());

            // The archive copy happens BEFORE any destructive step (failure
            // atomicity): a copy failure returns an isError with NOTHING destroyed
            // and the store still open.
            if (archive.has_value()) {
                // Archiving is only supported for rollback-journal dbs; a WAL-mode
                // store's `-wal` file would carry uncheckpointed pages.
                const std::string mode = store.journal_mode();
                if (mode == "wal") {
                    return mcp::McpToolResult{"reset supports rollback-journal dbs",
                                              /*is_error=*/true};
                }
                try {
                    std::filesystem::copy_file(store.db_path(), *archive,
                                               std::filesystem::copy_options::none);
                } catch (const std::filesystem::filesystem_error &ex) {
                    return mcp::McpToolResult{"reset: archive copy failed: " +
                                                  std::string(ex.what()),
                                              /*is_error=*/true};
                }
            }

            // Destructive sequence: close, then remove the sidecars FIRST and the
            // db LAST, so any real failure leaves the old db intact for reopen.
            // An absent sidecar (clear error_code, remove returns false) counts
            // as success.
            store.close();

            for (const std::filesystem::path &sidecar : db_sidecars(store.db_path())) {
                std::error_code remove_ec;
                std::filesystem::remove(sidecar, remove_ec);
                if (remove_ec) {
                    // The old db is still intact (removed last): reopen it and
                    // fail loudly; the tree is NOT cleared.
                    store.reopen();
                    return mcp::McpToolResult{"reset: failed to remove sidecar " +
                                                  sidecar.string() + ": " + remove_ec.message(),
                                              /*is_error=*/true};
                }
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
            store.reopen();

            tree = core::Tree{};

            // Reload the (1.0, 1.0) defaults the fresh store reports; beta/tau
            // are untouched.
            const auto [loss_baseline, fidelity_baseline] = store.load_calibration_baselines();
            calib.loss_baseline = loss_baseline;
            calib.fidelity_baseline = fidelity_baseline;

            if (was_empty) {
                return mcp::McpToolResult{"reset complete: tree was already empty",
                                          /*is_error=*/false};
            }

            std::string result =
                "reset complete: tree cleared (was nodes=" + std::to_string(tallies.nodes) +
                " leaves=" + std::to_string(tallies.leaves) + " root=" + root_text + ")";
            if (archive.has_value()) {
                result += " archived=" + *archive;
            }
            result += " store is empty (0 nodes, loss_baseline=" + std::to_string(loss_baseline) +
                      ", fidelity_baseline=" + std::to_string(fidelity_baseline) + ")";
            return mcp::McpToolResult{result, /*is_error=*/false};
        });
}

}  // namespace setr::app
