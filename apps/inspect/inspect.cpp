// Command-line parsing, read-only SQLite probing, and tree inspection for
// setr-inspect. parse_args mirrors the hand-rolled CLI style of
// apps/mcp-server/main.cpp (no new dependencies; conversion-clean number
// parsing under -Wconversion and -Wsign-conversion). The text and JSON
// formatters share the fmt_float/format_row/join_ids helpers below.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "sqlite3.h"

#include "setr/core/faithfulness.hpp"
#include "setr/core/fidelity.hpp"

#include "inspect.hpp"

namespace setr::inspect {

namespace {

// Parses a decimal size >= min_value, conversion-clean under
// -Wconversion/-Wsign-conversion (mirrors apps/mcp-server/main.cpp::parse_size).
bool parse_size(std::string_view text, std::size_t min_value, std::size_t &out) {
    // Fail fast on a leading sign: strtoull("-1") succeeds as ULLONG_MAX without
    // setting errno, silently becoming the max size instead of a usage error.
    if (text.empty() || text.front() == '-' || text.front() == '+') {
        return false;
    }
    std::string owned(text);
    char *end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(owned.c_str(), &end, 10);
    if (errno == ERANGE) {
        return false;  // overflow clamped to ULLONG_MAX; the caller reports
                       // the invalid value with the flag's name
    }
    if (end == owned.c_str() || *end != '\0') {
        return false;
    }
    const unsigned long long size_max =
        static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max());
    if (value < static_cast<unsigned long long>(min_value) || value > size_max) {
        return false;
    }
    out = static_cast<std::size_t>(value);
    return true;
}

// Parses a decimal node id (--node). Node ids are 64-bit on every supported
// platform, so the size_t parse above is lossless once it passes.
bool parse_node_id(std::string_view text, std::uint64_t &out) {
    std::size_t parsed = 0;
    if (!parse_size(text, /*min_value=*/0, parsed)) {
        return false;
    }
    out = static_cast<std::uint64_t>(parsed);
    return true;
}

}  // namespace

Options parse_args(int argc, char **argv) {
    Options opts;
    // --truncate has a non-zero default, so explicitness (not the value) is
    // what host-mode rejection must see; tracked here, not in Options.
    bool truncate_explicit = false;
    // --port/--no-open are host-only flags, so presence (not the value) is
    // what the non-host rejection must see; tracked here, not in Options.
    bool port_explicit = false;
    bool no_open_explicit = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help") {
            opts.help = true;
            return opts;
        }
        const auto value_of = [&]() -> std::optional<std::string_view> {
            if (i + 1 >= argc) {
                return std::nullopt;
            }
            return std::string_view(argv[++i]);
        };
        if (arg == "--db") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value()) {
                throw std::invalid_argument("missing value for --db");
            }
            if (value->empty()) {
                throw std::invalid_argument("--db requires a non-empty path");
            }
            opts.db_path = std::string(*value);
        } else if (arg == "--node") {
            const std::optional<std::string_view> value = value_of();
            std::uint64_t node_id = 0;
            if (!value.has_value()) {
                throw std::invalid_argument("missing value for --node");
            }
            if (!parse_node_id(*value, node_id)) {
                throw std::invalid_argument("invalid value for --node: " + std::string(*value));
            }
            opts.node_id = node_id;
        } else if (arg == "--flat") {
            opts.flat = true;
        } else if (arg == "--json") {
            opts.json = true;
        } else if (arg == "--full-vectors") {
            opts.full_vectors = true;
        } else if (arg == "--top-loss") {
            const std::optional<std::string_view> value = value_of();
            std::size_t count = 0;
            if (!value.has_value()) {
                throw std::invalid_argument("missing value for --top-loss");
            }
            if (!parse_size(*value, /*min_value=*/1, count)) {
                throw std::invalid_argument("invalid value for --top-loss: " + std::string(*value));
            }
            opts.top_loss = count;
        } else if (arg == "--top-fidelity") {
            const std::optional<std::string_view> value = value_of();
            std::size_t count = 0;
            if (!value.has_value()) {
                throw std::invalid_argument("missing value for --top-fidelity");
            }
            if (!parse_size(*value, /*min_value=*/1, count)) {
                throw std::invalid_argument("invalid value for --top-fidelity: " +
                                            std::string(*value));
            }
            opts.top_fidelity = count;
        } else if (arg == "--top-faithfulness") {
            const std::optional<std::string_view> value = value_of();
            std::size_t count = 0;
            if (!value.has_value()) {
                throw std::invalid_argument("missing value for --top-faithfulness");
            }
            if (!parse_size(*value, /*min_value=*/1, count)) {
                throw std::invalid_argument("invalid value for --top-faithfulness: " +
                                            std::string(*value));
            }
            opts.top_faithfulness = count;
        } else if (arg == "--truncate") {
            const std::optional<std::string_view> value = value_of();
            std::size_t count = 0;
            if (!value.has_value()) {
                throw std::invalid_argument("missing value for --truncate");
            }
            if (!parse_size(*value, /*min_value=*/0, count)) {
                throw std::invalid_argument("invalid value for --truncate: " + std::string(*value));
            }
            opts.truncate = count;
            truncate_explicit = true;
        } else if (arg == "--port") {
            const std::optional<std::string_view> value = value_of();
            std::size_t port = 0;
            if (!value.has_value()) {
                throw std::invalid_argument("missing value for --port");
            }
            if (!parse_size(*value, /*min_value=*/0, port)) {
                throw std::invalid_argument("invalid value for --port: " + std::string(*value));
            }
            if (port > 65535) {
                throw std::invalid_argument("invalid value for --port: " + std::string(*value) +
                                            " (must be <= 65535)");
            }
            opts.port = static_cast<std::uint16_t>(port);
            port_explicit = true;
        } else if (arg == "--no-open") {
            opts.open_browser = false;
            no_open_explicit = true;
        } else if (arg == "host") {
            opts.host = true;
        } else if (arg.starts_with("-")) {
            throw std::invalid_argument("unknown option: " + std::string(arg));
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    if (opts.db_path.empty()) {
        throw std::invalid_argument("--db is required");
    }

    // host mode owns the CLI surface: every formatting flag would silently
    // change nothing, so each one fails loud with its own name. This runs
    // BEFORE the non-host combination rules below, which stay valid only
    // outside host mode — otherwise the dead `--full-vectors` branch would
    // never fire ("--full-vectors requires --json" would claim it first).
    if (opts.host) {
        const char *offending_flag = nullptr;
        if (opts.node_id.has_value()) {
            offending_flag = "--node";
        } else if (opts.flat) {
            offending_flag = "--flat";
        } else if (opts.json) {
            offending_flag = "--json";
        } else if (opts.full_vectors) {
            offending_flag = "--full-vectors";
        } else if (opts.top_loss.has_value()) {
            offending_flag = "--top-loss";
        } else if (opts.top_fidelity.has_value()) {
            offending_flag = "--top-fidelity";
        } else if (opts.top_faithfulness.has_value()) {
            offending_flag = "--top-faithfulness";
        } else if (truncate_explicit) {
            offending_flag = "--truncate";
        }
        if (offending_flag != nullptr) {
            throw std::invalid_argument(std::string("option ") + offending_flag +
                                        " cannot be combined with host mode");
        }
    }
    // Host-only flags are equally meaningless outside host mode: --port and
    // --no-open fail loud instead of being silently accepted and ignored.
    // --db stays valid in both modes.
    if (!opts.host && port_explicit) {
        throw std::invalid_argument("option --port requires host mode");
    }
    if (!opts.host && no_open_explicit) {
        throw std::invalid_argument("option --no-open requires host mode");
    }

    // Combination rules, checked once at the end so each error reads clearly.
    if (opts.json && opts.flat) {
        throw std::invalid_argument("--json and --flat cannot be combined");
    }
    const bool wants_top = opts.top_loss.has_value() || opts.top_fidelity.has_value() ||
                           opts.top_faithfulness.has_value();
    if (wants_top && (opts.json || opts.flat)) {
        throw std::invalid_argument("--top-loss/--top-fidelity/--top-faithfulness cannot be "
                                    "combined with --json or --flat");
    }
    const int top_count = static_cast<int>(opts.top_loss.has_value()) +
                          static_cast<int>(opts.top_fidelity.has_value()) +
                          static_cast<int>(opts.top_faithfulness.has_value());
    if (top_count > 1) {
        throw std::invalid_argument(
            "--top-loss, --top-fidelity and --top-faithfulness are mutually exclusive");
    }
    if (opts.node_id.has_value() && (opts.flat || wants_top)) {
        throw std::invalid_argument("--node cannot be combined with --flat or "
                                    "--top-loss/--top-fidelity/--top-faithfulness");
    }
    if (opts.full_vectors && !opts.json) {
        throw std::invalid_argument("--full-vectors requires --json");
    }
    if (opts.full_vectors && opts.node_id.has_value()) {
        throw std::invalid_argument("--full-vectors cannot be combined with --node");
    }

    return opts;
}

// Human-readable flag reference for --help (main.cpp prints it).
std::string usage_text() {
    return std::string("Usage: setr-inspect --db <path> [host] [options]\n"
                       "\n"
                       "Required:\n"
                       "  --db <path>          SQLite database holding the tree (required, "
                       "non-empty)\n"
                       "\n"
                       "Options:\n"
                       "  host                 serve the tree over HTTP\n"
                       "  --port <n>           HTTP port for host mode, 0-65535 (default: 8123)\n"
                       "  --no-open            do not auto-open a browser in host mode\n"
                       "  --node <id>          inspect a single node by id\n"
                       "  --flat               flat listing of all nodes\n"
                       "  --json               JSON output\n"
                       "  --full-vectors       include full embedding vectors (requires --json)\n"
                       "  --top-loss <n>       top-n nodes by loss, n >= 1\n"
                       "  --top-fidelity <n>   top-n nodes by fidelity, n >= 1\n"
                       "  --top-faithfulness <n> top-n nodes by lowest faithfulness, n >= 1\n"
                       "  --truncate <n>       truncate node text to n characters (default: 60)\n"
                       "  --help               show this usage text\n"
                       "\n"
                       "Rules:\n"
                       "  --json and --flat are mutually exclusive; both are exclusive with\n"
                       "  --top-loss/--top-fidelity/--top-faithfulness, and the three top\n"
                       "  flags are mutually exclusive.\n"
                       "  --node is exclusive with --flat and --top-loss/--top-fidelity/\n"
                       "  --top-faithfulness.\n"
                       "  --full-vectors requires --json and is exclusive with --node.\n"
                       "  host mode is exclusive with --node/--flat/--json/--full-vectors/\n"
                       "  --top-loss/--top-fidelity/--top-faithfulness/--truncate.\n");
}

ProbeResult probe_readonly_db(const std::string &path) {
    sqlite3 *db = nullptr;
    const int open_rc = sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr);
    if (open_rc != SQLITE_OK) {
        sqlite3_close(db);
        return ProbeResult{ProbeStatus::NotSqlite, "", false};
    }
    static constexpr std::array<const char *, 4> kTables{"nodes", "edges", "root", "calibration"};
    for (const char *table_name : kTables) {
        sqlite3_stmt *stmt = nullptr;
        const int prepare_rc = sqlite3_prepare_v2(
            db, "SELECT name FROM sqlite_master WHERE type='table' AND name=?", -1, &stmt, nullptr);
        if (prepare_rc != SQLITE_OK) {
            sqlite3_finalize(stmt);
            sqlite3_close(db);
            return ProbeResult{ProbeStatus::NotSqlite, "", false};
        }
        sqlite3_bind_text(stmt, 1, table_name, -1, SQLITE_STATIC);
        const int step_rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        if (step_rc == SQLITE_DONE) {
            sqlite3_close(db);
            return ProbeResult{ProbeStatus::MissingTable, std::string(table_name), false};
        }
        if (step_rc != SQLITE_ROW) {
            // A genuine step error (e.g. SQLITE_CORRUPT) is not a missing
            // table; fail loud as "not a SQLite database".
            sqlite3_close(db);
            return ProbeResult{ProbeStatus::NotSqlite, "", false};
        }
    }
    sqlite3_stmt *stmt = nullptr;
    const int prepare_rc =
        sqlite3_prepare_v2(db, "SELECT node_id FROM root LIMIT 1", -1, &stmt, nullptr);
    if (prepare_rc != SQLITE_OK) {
        sqlite3_finalize(stmt);
        sqlite3_close(db);
        return ProbeResult{ProbeStatus::NotSqlite, "", false};
    }
    const int step_rc = sqlite3_step(stmt);
    const bool root_row_present = step_rc == SQLITE_ROW;
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return ProbeResult{ProbeStatus::Ok, "", root_row_present};
}

namespace {

// Builds the NodeInfo snapshot of `node` as seen at `depth` in the walk, with
// `parent` recorded from the local parent map (std::nullopt for the root).
NodeInfo make_node_info(const core::Node &node, std::size_t depth,
                        std::optional<core::NodeId> parent) {
    NodeInfo info;
    info.id = node.id;
    info.text = node.text;
    info.is_leaf = node.is_leaf;
    info.loss = node.loss;

    // L2 norm of the per-dimension fidelity vector; an empty vector (the
    // fidelity DP never ran) is a zero norm, not an error here.
    double norm_sq = 0.0;
    for (const float value : node.fidelity) {
        norm_sq += static_cast<double>(value) * static_cast<double>(value);
    }
    info.fidelity_norm = node.fidelity.empty() ? 0.0F : static_cast<float>(std::sqrt(norm_sq));

    info.subtree_depth = node.subtree_depth;
    info.arity = node.child_ids.size();
    info.depth = depth;
    info.parent = parent;
    info.child_ids = node.child_ids;
    info.fidelity = node.fidelity;
    info.embedding_dim = node.own_embedding.values.size();
    info.embedding = node.own_embedding.values;
    const std::size_t head_size = std::min<std::size_t>(8, info.embedding_dim);
    info.embedding_head.reserve(head_size);
    for (std::size_t i = 0; i < head_size; ++i) {
        info.embedding_head.push_back(node.own_embedding.values[i]);
    }
    // Faithfulness: pure cosine between own_embedding and centroid = emb + fid.
    // Empty own_embedding has no direction => unknown (nullopt, not a throw).
    // Leaves (empty fidelity or zero-norm) => 100; zero-norm embedding or
    // centroid near zero => nullopt (unknown). Dimension mismatch on a valid
    // tree should not happen (embedding_dim == fidelity_dim for all nodes —
    // ADR-0003); for robustness on synthetic fixtures the mismatch is treated
    // as unknown rather than a hard throw, keeping inspection usable.
    if (node.own_embedding.values.empty()) {
        info.faithfulness = std::nullopt;
    } else {
        try {
            info.faithfulness = core::compute_faithfulness(node.own_embedding, node.fidelity);
        } catch (const std::logic_error &) {
            info.faithfulness = std::nullopt;
        }
    }
    return info;
}

// Accumulators threaded through the pure pre-order walk.
struct WalkState {
    std::set<core::NodeId> visited;
    std::map<core::NodeId, core::NodeId> parent_of;
    std::map<core::NodeId, std::size_t> walked_index;
};

// Pre-order DFS from `id` (child_ids order): snapshots every walked node into
// `out.nodes`, accumulates tallies, and flags revisited children as cycles.
// Iterative with an explicit stack so a pathological deep chain in a corrupt
// DB cannot overflow the call stack; children are pushed in reverse so the
// first child pops first, preserving recursive pre-order exactly.
void walk_preorder(const core::Tree &tree, core::NodeId id, WalkState &state, Inspection &out) {
    struct Frame {
        core::NodeId node_id = 0;
        std::size_t depth = 0;
    };

    std::vector<Frame> stack;
    stack.push_back(Frame{id, 0});

    while (!stack.empty()) {
        const Frame frame = stack.back();
        stack.pop_back();

        // Mark on pop: a node enqueued twice is walked once, and the second
        // pop emits the diagnostic instead of descending again.
        if (!state.visited.insert(frame.node_id).second) {
            out.warnings.push_back("[cycle] node " + std::to_string(frame.node_id) + " revisited");
            continue;
        }

        // Resolves through Tree::node, which throws std::out_of_range for an
        // id outside the arena — a corrupt tree halts loudly instead of
        // walking on.
        const core::Node &node = tree.node(frame.node_id);

        const std::size_t index = out.nodes.size();
        const auto parent_it = state.parent_of.find(frame.node_id);
        out.nodes.push_back(make_node_info(node, frame.depth,
                                           parent_it != state.parent_of.end()
                                               ? std::optional<core::NodeId>(parent_it->second)
                                               : std::nullopt));
        state.walked_index.emplace(frame.node_id, index);

        ++out.node_count;
        if (node.is_leaf) {
            ++out.leaf_count;
        } else {
            ++out.internal_count;
        }
        out.max_depth = std::max(out.max_depth, frame.depth);
        out.max_arity = std::max(out.max_arity, node.child_ids.size());

        // Push in reverse so child_ids[0] pops first; the parent recorded at
        // push time is the one the first pop sees (recursive first-encounter).
        const std::vector<core::NodeId> children = tree.children(frame.node_id);
        for (const core::NodeId child : std::views::reverse(children)) {
            state.parent_of[child] = frame.node_id;
            stack.emplace_back(child, frame.depth + 1);
        }
    }
}

}  // namespace

Inspection load_inspection(const core::Tree &tree, float loss_baseline, float fidelity_baseline,
                           std::optional<std::uint64_t> wanted, bool root_row_present) {
    Inspection inspection;
    inspection.root_id = tree.root();
    inspection.loss_baseline = loss_baseline;
    inspection.fidelity_baseline = fidelity_baseline;
    inspection.defaults_in_effect = loss_baseline == 1.0F && fidelity_baseline == 1.0F;

    // A missing root table row still leaves the arena walkable, so we walk the
    // stored root id (node 0) and say so.
    if (!root_row_present && !tree.empty()) {
        inspection.warnings.emplace_back("no root row; walking from node 0");
    }

    WalkState state;
    if (!tree.empty()) {
        walk_preorder(tree, tree.root(), state, inspection);
    }

    // Per-node health warnings in node id order (walked nodes only; a `wanted`
    // extra does not participate). The loss warning compares PER-LEVEL loss
    // (raw loss divided by subtree_depth + 1) against the per-level baseline —
    // the same convention as the capability score and maintenance gates.
    for (const auto &[node_id, index] : state.walked_index) {
        const NodeInfo &info = inspection.nodes[index];
        if (loss_baseline > 0.0F && per_level_loss(tree.node(node_id)) > 2.0F * loss_baseline) {
            inspection.warnings.push_back("node " + std::to_string(node_id) +
                                          " per-level loss exceeds 2.0x loss baseline");
        }
        if (fidelity_baseline > 0.0F && info.fidelity_norm > 2.0F * fidelity_baseline) {
            inspection.warnings.push_back("node " + std::to_string(node_id) +
                                          " fidelity exceeds 2.0x fidelity baseline");
        }
        // Faithfulness warnings: dim mismatch (embedding/fidelity dim differ while both
        // non-empty) is distinct from generic unknown (r<eps) and gets its own
        // "faithfulness unknown (embedding/fidelity dim mismatch)" warning; the
        // generic r<eps/zero-norm unknown stays silent. Low faithfulness (<50%)
        // suggests drift (ADR-0003 pure cosine; healthy median ~84%). Unknown
        // faithfulness other than dim mismatch cannot be assessed, so no warning.
        // Ordering stays per-node id: loss → fidelity → faithfulness (map iteration).
        const core::Node &orig = tree.node(node_id);
        const bool dim_mismatch = !orig.own_embedding.values.empty() && !orig.fidelity.empty() &&
                                  orig.fidelity.size() != orig.own_embedding.values.size();
        if (dim_mismatch) {
            inspection.warnings.push_back(
                "node " + std::to_string(node_id) +
                " faithfulness unknown (embedding/fidelity dim mismatch)");
        } else if (info.faithfulness.has_value() && *info.faithfulness < 50) {
            inspection.warnings.push_back("node " + std::to_string(node_id) + " low faithfulness " +
                                          std::to_string(*info.faithfulness) + "%");
        }
    }

    if (wanted.has_value()) {
        const core::NodeId wanted_id = *wanted;
        try {
            const core::Node &node = tree.node(wanted_id);
            if (!state.visited.count(wanted_id)) {
                // Valid but unreachable from the root: report it standalone
                // without touching the walk tallies.
                inspection.nodes.push_back(make_node_info(node, /*depth=*/0, std::nullopt));
            }
        } catch (const std::out_of_range &) {
            throw std::invalid_argument("unknown node id " + std::to_string(wanted_id));
        }
    }

    return inspection;
}

namespace {

// Replaces every invalid UTF-8 sequence with U+FFFD (EF BF BD); the result
// is always valid UTF-8 for safe JSON dumping (nlohmann::json::dump rejects
// invalid UTF-8 with type_error.316). Mirrors the helper in host.cpp — each
// TU owns its copy to keep the CLI and host decoupled.
std::string sanitize_utf8(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c <= 0x7Fu) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u) {
                out.push_back(s[i]);
                out.push_back(s[i + 1]);
                i += 2;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xE0u) {
            if (i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0xA0u &&
                static_cast<unsigned char>(s[i + 1]) <= 0xBFu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xE1u && c <= 0xECu) {
            if (i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xEDu) {
            if (i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x80u &&
                static_cast<unsigned char>(s[i + 1]) <= 0x9Fu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xEEu && c <= 0xEFu) {
            if (i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xF0u) {
            if (i + 3 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x90u &&
                static_cast<unsigned char>(s[i + 1]) <= 0xBFu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xF1u && c <= 0xF3u) {
            if (i + 3 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xF4u) {
            if (i + 3 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x80u &&
                static_cast<unsigned char>(s[i + 1]) <= 0x8Fu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        out.append("\xEF\xBF\xBD");
        ++i;
    }
    return out;
}

// Truncates `s` to `n` bytes (n==0 disables) with a trailing ellipsis, but
// never splits a UTF-8 codepoint: the sanitized prefix is cut back to the
// previous character boundary when n lands inside a multi-byte sequence.
std::string truncate_text(const std::string &s, std::size_t n) {
    const std::string clean = sanitize_utf8(s);
    if (n == 0 || clean.size() <= n) {
        return clean;
    }
    std::size_t cut = n;
    while (cut > 0 && cut < clean.size() &&
           (static_cast<unsigned char>(clean[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return clean.substr(0, cut) + "...";
}

// Formats a float with %.6g, matching the number rendering used for JSON.
std::string fmt_float(float v) {
    std::array<char, 32> buf{};
    std::snprintf(buf.data(), buf.size(), "%.6g", static_cast<double>(v));
    return std::string(buf.data());
}

// One flat row, shared by format_dump and format_flat; the dump adds the
// depth indent around it. Faithfulness mirrors context.cpp tag style:
// faith=XX% when known, faith=unknown otherwise.
std::string format_row(const NodeInfo &info, std::size_t truncate) {
    std::string row = "[" + std::to_string(info.id) + "] ";
    row += info.is_leaf ? "LEAF" : "INTERNAL";
    row += " loss=" + fmt_float(info.loss);
    row += " fid=" + fmt_float(info.fidelity_norm);
    if (info.faithfulness.has_value()) {
        row += " faith=" + std::to_string(*info.faithfulness) + "%";
    } else {
        row += " faith=unknown";
    }
    row += " depth=" + std::to_string(info.depth);
    row += " arity=" + std::to_string(info.arity);
    row += " \"" + truncate_text(info.text, truncate) + "\"\n";
    return row;
}

// Space-separated decimals for a child id vector.
std::string join_ids(const std::vector<std::uint64_t> &ids) {
    std::string out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) {
            out += " ";
        }
        out += std::to_string(ids[i]);
    }
    return out;
}

// Space-separated %.6g values for a float vector.
std::string join_floats(const std::vector<float> &values) {
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out += " ";
        }
        out += fmt_float(values[i]);
    }
    return out;
}

}  // namespace

std::string format_dump(const Inspection &ins, std::size_t truncate) {
    std::string out;
    out += "tree root=" + std::to_string(ins.root_id);
    out += " nodes=" + std::to_string(ins.node_count);
    out += " leaves=" + std::to_string(ins.leaf_count);
    out += " internal=" + std::to_string(ins.internal_count);
    out += " max_depth=" + std::to_string(ins.max_depth);
    out += " max_arity=" + std::to_string(ins.max_arity);
    out += "\n";
    out += "loss_baseline=" + fmt_float(ins.loss_baseline);
    out += " fidelity_baseline=" + fmt_float(ins.fidelity_baseline);
    if (ins.defaults_in_effect) {
        out += " (defaults in effect)";
    }
    out += "\n";
    for (const NodeInfo &info : ins.nodes) {
        out.append(info.depth * 2, ' ');
        out += format_row(info, truncate);
    }
    return out;
}

std::string format_node_text(const Inspection &ins, std::uint64_t id) {
    for (const NodeInfo &info : ins.nodes) {
        if (info.id == id) {
            std::string out;
            out += "[node " + std::to_string(id) + "]\n";
            out += "type: ";
            out += info.is_leaf ? "LEAF" : "INTERNAL";
            out += "\n";
            out += "depth: " + std::to_string(info.depth) + "\n";
            out += "parent: ";
            out += info.parent.has_value() ? std::to_string(*info.parent) : "none";
            out += "\n";
            out += "loss: " + fmt_float(info.loss) + "\n";
            out += "fidelity: " + fmt_float(info.fidelity_norm) + "\n";
            if (info.faithfulness.has_value()) {
                out += "faithfulness: " + std::to_string(*info.faithfulness) + "%\n";
            } else {
                out += "faithfulness: unknown\n";
            }
            out += "subtree_depth: " + std::to_string(info.subtree_depth) + "\n";
            out += "arity: " + std::to_string(info.arity) + "\n";
            out += "child_ids: ";
            out += info.child_ids.empty() ? "none" : join_ids(info.child_ids);
            out += "\n";
            out += "fidelity_vector: ";
            out += info.fidelity.empty() ? "none" : join_floats(info.fidelity);
            out += "\n";
            out += "embedding_dim: " + std::to_string(info.embedding_dim) + "\n";
            out += "embedding_head: ";
            out += info.embedding_head.empty() ? "none" : join_floats(info.embedding_head);
            out += "\n";
            out += "text: " + info.text + "\n";
            return out;
        }
    }
    return "unknown node id " + std::to_string(id) + "\n";
}

std::string format_flat(const Inspection &ins, std::size_t truncate) {
    std::string out;
    for (const NodeInfo &info : ins.nodes) {
        out += format_row(info, truncate);
    }
    return out;
}

std::vector<std::size_t> top_indices(const Inspection &inspection, bool by_loss, std::size_t n) {
    return top_indices(inspection, by_loss ? TopBy::Loss : TopBy::Fidelity, n);
}

std::vector<std::size_t> top_indices(const Inspection &inspection, TopBy by, std::size_t n) {
    // Index sort keeps the inspection read-only. Loss/fidelity use only < so
    // NaNs stay a strict weak ordering and fall through to the ascending-id tie
    // break. Faithfulness is lowest-first (most unfaithful top); unknown
    // (nullopt) sorts last and never outranks a known value. CLI/host top
    // faithfulness is always lowest-first; the web Flat table allows asc/desc
    // toggle (null last either way) — intentional asymmetry.
    std::vector<std::size_t> order;
    order.reserve(inspection.nodes.size());
    for (std::size_t i = 0; i < inspection.nodes.size(); ++i) {
        order.push_back(i);
    }
    if (by == TopBy::Faithfulness) {
        std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
            const std::optional<int> lhs_faith = inspection.nodes[lhs].faithfulness;
            const std::optional<int> rhs_faith = inspection.nodes[rhs].faithfulness;
            if (lhs_faith.has_value() != rhs_faith.has_value()) {
                return lhs_faith.has_value() && !rhs_faith.has_value();
            }
            if (!lhs_faith.has_value()) {
                return inspection.nodes[lhs].id < inspection.nodes[rhs].id;
            }
            if (*lhs_faith != *rhs_faith) {
                return *lhs_faith < *rhs_faith;
            }
            return inspection.nodes[lhs].id < inspection.nodes[rhs].id;
        });
    } else {
        const bool by_loss = by == TopBy::Loss;
        std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
            const float lhs_score =
                by_loss ? inspection.nodes[lhs].loss : inspection.nodes[lhs].fidelity_norm;
            const float rhs_score =
                by_loss ? inspection.nodes[rhs].loss : inspection.nodes[rhs].fidelity_norm;
            if (lhs_score > rhs_score) {
                return true;
            }
            if (rhs_score > lhs_score) {
                return false;
            }
            return inspection.nodes[lhs].id < inspection.nodes[rhs].id;
        });
    }
    if (order.size() > n) {
        order.resize(n);
    }
    return order;
}

std::string format_top(const Inspection &ins, bool by_loss, std::size_t n, std::size_t truncate) {
    return format_top(ins, by_loss ? TopBy::Loss : TopBy::Fidelity, n, truncate);
}

std::string format_top(const Inspection &ins, TopBy by, std::size_t n, std::size_t truncate) {
    std::string out = "top " + std::to_string(n) + " by ";
    if (by == TopBy::Loss) {
        out += "loss";
    } else if (by == TopBy::Fidelity) {
        out += "fidelity";
    } else {
        out += "faithfulness";
    }
    out += ":\n";
    for (const std::size_t index : top_indices(ins, by, n)) {
        out += format_row(ins.nodes[index], truncate);
    }
    return out;
}

std::string format_warnings(const Inspection &ins) {
    if (ins.warnings.empty()) {
        return "";
    }
    std::string out = "warnings:\n";
    for (const std::string &warning : ins.warnings) {
        out += "  " + warning + "\n";
    }
    return out;
}

namespace {

// Node keys shared by both JSON modes; the mode-specific vector keys
// (child_ids/fidelity/embedding_head vs fidelity/own_embedding) are added by
// format_json after the shared body is built. Text is sanitized to valid
// UTF-8 so dump() never throws type_error.316 on arbitrary DB bytes.
nlohmann::json node_json_base(const NodeInfo &info) {
    nlohmann::json node;
    node["id"] = info.id;
    node["parent"] = info.parent;
    node["depth"] = info.depth;
    node["type"] = info.is_leaf ? "leaf" : "internal";
    node["loss"] = info.loss;
    node["fidelity_norm"] = info.fidelity_norm;
    if (info.faithfulness.has_value()) {
        node["faithfulness"] = *info.faithfulness;
    } else {
        node["faithfulness"] = nullptr;
    }
    node["subtree_depth"] = info.subtree_depth;
    node["arity"] = info.arity;
    node["text"] = sanitize_utf8(info.text);
    node["embedding_dim"] = info.embedding_dim;
    return node;
}

}  // namespace

std::string format_json(const Inspection &ins, bool full_vectors,
                        std::optional<std::uint64_t> node_only) {
    nlohmann::json meta;
    meta["node_count"] = ins.node_count;
    meta["leaf_count"] = ins.leaf_count;
    meta["internal_count"] = ins.internal_count;
    meta["max_depth"] = ins.max_depth;
    meta["max_arity"] = ins.max_arity;
    meta["root_id"] = ins.root_id;
    meta["loss_baseline"] = ins.loss_baseline;
    meta["fidelity_baseline"] = ins.fidelity_baseline;
    meta["defaults_in_effect"] = ins.defaults_in_effect;
    meta["warnings"] = ins.warnings;

    nlohmann::json output;
    output["meta"] = std::move(meta);
    if (node_only.has_value()) {
        const NodeInfo *found = nullptr;
        for (const NodeInfo &info : ins.nodes) {
            if (info.id == *node_only) {
                found = &info;
                break;
            }
        }
        if (found == nullptr) {
            throw std::invalid_argument("unknown node id " + std::to_string(*node_only));
        }
        nlohmann::json node = node_json_base(*found);
        node["child_ids"] = found->child_ids;
        node["fidelity"] = found->fidelity;
        node["embedding_head"] = found->embedding_head;
        if (full_vectors) {
            node["own_embedding"] = found->embedding;
        }
        output["node"] = std::move(node);
    } else {
        nlohmann::json nodes = nlohmann::json::array();
        for (const NodeInfo &info : ins.nodes) {
            nlohmann::json node = node_json_base(info);
            if (full_vectors) {
                node["fidelity"] = info.fidelity;
                node["own_embedding"] = info.embedding;
            }
            nodes.push_back(std::move(node));
        }
        output["nodes"] = std::move(nodes);
    }
    return output.dump(2) + "\n";
}

}  // namespace setr::inspect
