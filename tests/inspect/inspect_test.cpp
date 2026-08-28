// Inspect seam tests: the tree-dump formatters (inspect.cpp, compiled directly
// into the test — see tests/inspect/CMakeLists.txt).
//
// Zero-dependency assert harness (mirrors tests/store/sqlite_tree_store_test.cpp):
// CHECK macro + main returning failure. A known 8-node tree is saved via
// SqliteTreeStore to a REAL temp file, reloaded, and every check exercises the
// inspect seam on the reloaded tree (so on-disk serialization is genuinely
// exercised, not just in-memory construction).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include "setr/core/embedding.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/store/sqlite_tree_store.hpp"

#include "inspect.hpp"

namespace core = setr::core;
namespace store = setr::store;
namespace inspect = setr::inspect;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

// A unique temp db path under the system temp dir; removed on destruction.
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_inspect_test_" +
                                 std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                                 std::to_string(g_serial++);
        path = std::filesystem::temp_directory_path() / name;
    }
    ~TempDb() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    static int g_serial;
};
int TempDb::g_serial = 0;

core::Embedding make_emb(std::vector<float> values) {
    core::Embedding e;
    e.values = std::move(values);
    return e;
}

// The canonical 8-node tree under test:
//   root(0) -> alpha(1), beta(2); beta -> gamma(3), delta(4), epsilon(5), zeta(6);
//   gamma -> eta(7). Loss/fidelity/subtree_depth/own_embedding per spec.
core::Tree make_tree() {
    core::Tree t;

    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.loss = 1.5F;
    root.fidelity = {0.9F, 0.1F};
    root.subtree_depth = 3;
    root.own_embedding = make_emb({0.5F, 0.25F});
    t.add_node(std::move(root));  // id 0

    core::Node alpha;
    alpha.text = "alpha";
    alpha.is_leaf = true;
    alpha.loss = 0.2F;
    alpha.fidelity = {0.8F};
    alpha.subtree_depth = 0;
    alpha.own_embedding = make_emb({0.1F});
    t.add_node(std::move(alpha));  // id 1

    core::Node beta;
    beta.text = "beta";
    beta.is_leaf = false;
    beta.loss = 0.9F;
    beta.fidelity = {0.7F, 0.2F, 0.1F};
    beta.subtree_depth = 2;
    beta.own_embedding = make_emb({0.3F, 0.6F});
    t.add_node(std::move(beta));  // id 2

    core::Node gamma;
    gamma.text = "gamma";
    gamma.is_leaf = false;
    gamma.loss = 0.4F;
    gamma.fidelity = {0.6F, 0.3F};
    gamma.subtree_depth = 1;
    gamma.own_embedding = make_emb({0.2F, 0.4F});
    t.add_node(std::move(gamma));  // id 3

    core::Node delta;
    delta.text = "delta";
    delta.is_leaf = true;
    delta.loss = 0.4F;
    delta.fidelity = {0.5F, 0.4F};
    delta.subtree_depth = 0;
    delta.own_embedding = make_emb({0.9F});
    t.add_node(std::move(delta));  // id 4

    core::Node epsilon;
    epsilon.text = "epsilon";
    epsilon.is_leaf = true;
    epsilon.loss = 0.1F;
    epsilon.fidelity = {0.9F, 0.1F};
    epsilon.subtree_depth = 0;
    epsilon.own_embedding = make_emb({0.7F});
    t.add_node(std::move(epsilon));  // id 5

    core::Node zeta;
    zeta.text = "zeta";
    zeta.is_leaf = true;
    zeta.loss = 0.6F;
    zeta.fidelity = {0.4F};
    zeta.subtree_depth = 0;
    zeta.own_embedding = make_emb({0.8F, 0.2F});
    t.add_node(std::move(zeta));  // id 6

    core::Node eta;
    eta.text = "eta";
    eta.is_leaf = true;
    eta.loss = 0.3F;
    eta.fidelity = {0.3F};
    eta.subtree_depth = 0;
    eta.own_embedding = make_emb({0.6F});
    t.add_node(std::move(eta));  // id 7

    t.node(0).child_ids = {1, 2};
    t.node(2).child_ids = {3, 4, 5, 6};
    t.node(3).child_ids = {7};

    t.set_root(0);
    return t;
}

// Saves the canonical tree (plus 1.0/1.0 calibration baselines) to a fresh
// temp db and reloads it; every check group runs on the round-tripped tree.
core::Tree load_saved_tree() {
    const TempDb db;
    store::SqliteTreeStore store(db.path);
    store.save_tree(make_tree());
    // calibration retired
    return store.load_tree();
}

std::vector<std::string> split_lines(const std::string &text) {
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            lines.push_back(text.substr(start));
            break;
        }
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

std::vector<std::string> non_empty_lines(const std::string &text) {
    std::vector<std::string> out;
    for (const std::string &line : split_lines(text)) {
        if (!line.empty()) {
            out.push_back(line);
        }
    }
    return out;
}

// Rows are dump/flat lines whose first non-space char is '[' (the two header
// lines of format_dump never match).
std::size_t row_count(const std::string &text) {
    std::size_t count = 0;
    for (const std::string &line : split_lines(text)) {
        std::size_t first = 0;
        while (first < line.size() && line[first] == ' ') {
            ++first;
        }
        if (first < line.size() && line[first] == '[') {
            ++count;
        }
    }
    return count;
}

std::size_t leading_spaces(const std::string &line) {
    std::size_t n = 0;
    while (n < line.size() && line[n] == ' ') {
        ++n;
    }
    return n;
}

// Depth indent (leading spaces) of the dump row containing `marker`.
std::size_t indent_of_row(const std::string &text, const std::string &marker) {
    for (const std::string &line : split_lines(text)) {
        if (line.find(marker) != std::string::npos) {
            return leading_spaces(line);
        }
    }
    return static_cast<std::size_t>(-1);
}

void run_summary_counts() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);
    CHECK(ins.node_count == 8, "node_count must be 8", "summary counts");
    CHECK(ins.leaf_count == 5, "leaf_count must be 5 (1,4,5,6,7)", "summary counts");
    CHECK(ins.internal_count == 3, "internal_count must be 3 (0,2,3)", "summary counts");
    CHECK(ins.max_depth == 3, "max_depth must be 3 (0->2->3->7)", "summary counts");
    CHECK(ins.max_arity == 4, "max_arity must be 4 (node 2)", "summary counts");
    CHECK(ins.root_id == 0, "root_id must be 0", "summary counts");
    // loss_baseline / defaults_in_effect retired — JSON meta must not contain them
    {
        const nlohmann::json j =
            nlohmann::json::parse(inspect::format_json(ins, false, std::nullopt));
        CHECK(!j["meta"].contains("loss_baseline"), "meta must not contain loss_baseline",
              "summary counts");
        CHECK(!j["meta"].contains("defaults_in_effect"), "meta must not contain defaults_in_effect",
              "summary counts");
        CHECK(!j["meta"].contains("fidelity_baseline"), "meta must not contain fidelity_baseline",
              "summary counts");
        CHECK(j.dump().find("loss_baseline") == std::string::npos,
              "dump must not contain loss_baseline", "summary counts");
    }
    // The canonical 8-node fixture has four dim-mismatched nodes (2,4,5,6):
    // embedding dim != fidelity dim — treated as faithfulness unknown, not a throw.
    // Each emits a distinct "faithfulness unknown (embedding/fidelity dim mismatch)"
    // warning, kept per-node id order. No loss/fidelity warnings expected on this
    // tree (all per-level losses and fidelity norms < 2*baseline).
    CHECK(ins.warnings.size() == 4, "fixture must warn for the 4 dim-mismatched nodes",
          "summary counts");
    CHECK(ins.warnings[0] == "node 2 faithfulness unknown (embedding/fidelity dim mismatch)",
          "node 2 dim mismatch must be first (id order)", "summary counts");
    CHECK(ins.warnings[1] == "node 4 faithfulness unknown (embedding/fidelity dim mismatch)",
          "node 4 dim mismatch must be second", "summary counts");
    CHECK(ins.warnings[2] == "node 5 faithfulness unknown (embedding/fidelity dim mismatch)",
          "node 5 dim mismatch must be third", "summary counts");
    CHECK(ins.warnings[3] == "node 6 faithfulness unknown (embedding/fidelity dim mismatch)",
          "node 6 dim mismatch must be fourth", "summary counts");
}

void run_dump_format() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);
    const std::string dump = inspect::format_dump(ins, 0);

    CHECK(dump.find("tree root=0 nodes=8 leaves=5 internal=3 max_depth=3 "
                    "max_arity=4") != std::string::npos,
          "header line must carry the summary tallies", "dump format");
    CHECK(dump.find("[0] INTERNAL loss=1.5 fid=0.905538") != std::string::npos,
          "root row must render %.6g loss/fid", "dump format");
    CHECK(dump.find("depth=0 arity=2 \"root\"") != std::string::npos,
          "root row must render depth/arity and quoted text", "dump format");
    CHECK(dump.find("faith=") != std::string::npos, "dump rows must include faithfulness",
          "dump format");
    CHECK(row_count(dump) == 8, "dump must contain one row per node (8 rows)", "dump format");
    CHECK(dump.find("loss_baseline") == std::string::npos, "dump must not contain loss_baseline",
          "dump format");
    CHECK(dump.find("defaults_in_effect") == std::string::npos,
          "dump must not contain defaults_in_effect", "dump format");
    CHECK(indent_of_row(dump, "[2] ") == 2, "depth-1 row indents 2 spaces", "dump format");
    CHECK(indent_of_row(dump, "[7] ") == 6, "depth-3 row indents 6 spaces", "dump format");
}

void run_node_text() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);

    const std::string eta = inspect::format_node_text(ins, 7);
    CHECK(eta.find("parent: 3") != std::string::npos, "leaf eta must report its parent 3",
          "node text");
    CHECK(eta.find("child_ids: none") != std::string::npos, "leaf eta must report no children",
          "node text");
    CHECK(eta.find("text: eta") != std::string::npos, "leaf eta must report its text", "node text");

    const std::string root = inspect::format_node_text(ins, 0);
    CHECK(root.find("parent: none") != std::string::npos, "root must report no parent",
          "node text");
    CHECK(root.find("child_ids: 1 2") != std::string::npos, "root must report children 1 and 2",
          "node text");
    CHECK(root.find("embedding_dim: 2") != std::string::npos, "root must report embedding dim 2",
          "node text");
}

void run_unknown_node_throws() {
    const core::Tree loaded = load_saved_tree();
    bool threw = false;
    std::string message;
    try {
        (void)inspect::load_inspection(loaded, std::optional<std::uint64_t>(999), true);
    } catch (const std::invalid_argument &e) {
        threw = true;
        message = e.what();
    }
    CHECK(threw, "a wanted id outside the arena must throw std::invalid_argument", "unknown node");
    CHECK(message.find("unknown node id 999") != std::string::npos,
          "throw message must name the unknown id", "unknown node");
}

void run_json_node_only() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);

    const nlohmann::json j =
        nlohmann::json::parse(inspect::format_json(ins, false, std::optional<std::uint64_t>(3)));
    CHECK(j["meta"]["node_count"].get<std::size_t>() == 8, "meta.node_count must be 8",
          "json node-only");
    CHECK(j["node"]["type"].get<std::string>() == "internal", "gamma must be an internal node",
          "json node-only");
    CHECK(j["node"]["parent"].get<std::uint64_t>() == std::uint64_t(2), "gamma's parent must be 2",
          "json node-only");
    CHECK(j["node"]["text"].get<std::string>() == "gamma", "node-only output must be gamma",
          "json node-only");
    CHECK(j["node"]["fidelity"].size() == 2, "gamma's fidelity array must have 2 entries",
          "json node-only");
    CHECK(j["node"]["embedding_dim"].get<std::size_t>() == 2, "gamma's embedding_dim must be 2",
          "json node-only");
    CHECK(!j["node"].contains("own_embedding"), "node-only JSON must not expose own_embedding",
          "json node-only");
}

void run_json_all_nodes() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);

    {
        const nlohmann::json j =
            nlohmann::json::parse(inspect::format_json(ins, false, std::nullopt));
        CHECK(j["nodes"].size() == 8, "all-nodes JSON must list 8 nodes", "json all-nodes");
        CHECK(!j["meta"].contains("loss_baseline"), "meta must not contain loss_baseline",
              "json all-nodes");
        CHECK(!j["meta"].contains("defaults_in_effect"), "meta must not contain defaults_in_effect",
              "json all-nodes");
        bool no_vectors = true;
        for (const nlohmann::json &node : j["nodes"]) {
            if (node.contains("fidelity") || node.contains("own_embedding")) {
                no_vectors = false;
            }
        }
        CHECK(no_vectors, "without --full-vectors no node carries vector keys", "json all-nodes");
        CHECK(j["nodes"][2]["text"].get<std::string>() == "beta",
              "third node (pre-order index 2) must be beta", "json all-nodes");
    }

    {
        const nlohmann::json j =
            nlohmann::json::parse(inspect::format_json(ins, true, std::nullopt));
        CHECK(j["nodes"][2]["fidelity"].size() == 3, "beta's fidelity array must have 3 entries",
              "json full-vectors");
        CHECK(j["nodes"][2]["own_embedding"].size() == 2,
              "beta's own_embedding array must have 2 entries", "json full-vectors");
        CHECK(std::fabs(j["nodes"][2]["own_embedding"][0].get<double>() - 0.3) < 1e-6,
              "beta's own_embedding[0] must be ~0.3", "json full-vectors");
        CHECK(std::fabs(j["nodes"][2]["own_embedding"][1].get<double>() - 0.6) < 1e-6,
              "beta's own_embedding[1] must be ~0.6", "json full-vectors");
    }
}

// Group — --full-vectors must emit the COMPLETE own_embedding vector, not the
// 8-value head: a root with a 16-dim embedding survives the save/reload
// round-trip and formats with all 16 entries.
void run_full_vectors_full_dim() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = true;
    std::vector<float> values;
    values.reserve(16);
    for (int i = 0; i < 16; ++i) {
        values.push_back(static_cast<float>(i) * 0.25F);
    }
    root.own_embedding = make_emb(std::move(values));
    t.add_node(std::move(root));  // id 0
    t.set_root(0);

    const TempDb db;
    {
        store::SqliteTreeStore writer(db.path);
        writer.save_tree(t);
        // calibration retired
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);
    const nlohmann::json j =
        nlohmann::json::parse(inspect::format_json(ins, /*full_vectors=*/true, std::nullopt));

    CHECK(j["nodes"].size() == 1, "full-dim tree must list its single node",
          "full vectors full dim");
    CHECK(j["nodes"][0]["embedding_dim"].get<std::size_t>() == 16, "embedding_dim must be 16",
          "full vectors full dim");
    CHECK(j["nodes"][0]["own_embedding"].size() == 16,
          "own_embedding must emit all 16 values, not the 8-value head", "full vectors full dim");
    CHECK(std::fabs(j["nodes"][0]["own_embedding"][0].get<double>() - 0.0) < 1e-6,
          "own_embedding[0] must be ~0.0", "full vectors full dim");
    CHECK(std::fabs(j["nodes"][0]["own_embedding"][15].get<double>() - 3.75) < 1e-6,
          "own_embedding[15] must be ~3.75", "full vectors full dim");
}

void run_flat_order() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);

    const std::vector<std::string> rows = non_empty_lines(inspect::format_flat(ins, 0));
    CHECK(rows.size() == 8, "flat output must have one line per node", "flat order");
    const std::array<core::NodeId, 8> kPreorder{0, 1, 2, 3, 7, 4, 5, 6};
    bool in_order = true;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i].starts_with("[" + std::to_string(kPreorder[i]) + "] ")) {
            in_order = false;
        }
    }
    CHECK(in_order, "flat rows must follow pre-order 0,1,2,3,7,4,5,6", "flat order");
}

void run_top_loss() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);

    const std::vector<std::string> top3 = non_empty_lines(inspect::format_top(ins, true, 3, 0));
    CHECK(top3.size() == 4, "top-3 output must have header + 3 rows", "top loss");
    CHECK(top3[1].starts_with("[0] INTERNAL loss=1.5"), "top by loss starts with root (1.5)",
          "top loss");
    CHECK(top3[2].starts_with("[2] INTERNAL loss=0.9"), "second row must be beta (0.9)",
          "top loss");
    CHECK(top3[3].starts_with("[6] LEAF loss=0.6"), "third row must be zeta (0.6)", "top loss");

    const std::vector<std::string> top5 = non_empty_lines(inspect::format_top(ins, true, 5, 0));
    CHECK(top5.size() == 6, "top-5 output must have header + 5 rows", "top loss");
    CHECK(top5[4].starts_with("[3] ") && top5[5].starts_with("[4] "),
          "0.4 tie must order gamma (3) before delta (4)", "top loss");
}

// Group — top_indices: score-descending index order with ascending-id ties,
// bounded by n. Canonical tree losses by pre-order index (0,1,2,3,7,4,5,6):
// 1.5, 0.2, 0.9, 0.4, 0.3, 0.4, 0.1, 0.6.
void run_top_indices() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);

    const std::vector<std::size_t> all = inspect::top_indices(ins, true, 8);
    const std::array<std::size_t, 8> kByLoss{0, 2, 7, 3, 5, 4, 1, 6};
    bool in_order = all.size() == 8;
    for (std::size_t i = 0; in_order && i < 8; ++i) {
        in_order = all[i] == kByLoss[i];
    }
    CHECK(in_order, "top_indices must order nodes by loss descending", "top indices");
    CHECK(all[3] == 3 && all[4] == 5, "0.4 loss tie must order gamma (id 3) before delta (id 4)",
          "top indices");

    const std::vector<std::size_t> top3 = inspect::top_indices(ins, true, 3);
    CHECK(top3.size() == 3 && top3[0] == 0 && top3[1] == 2 && top3[2] == 7,
          "top_indices(3) must take the three highest-loss nodes", "top indices");

    const std::vector<std::size_t> many = inspect::top_indices(ins, true, 100);
    CHECK(many.size() == 8, "n larger than the node count must return all nodes", "top indices");

    const std::vector<std::size_t> none = inspect::top_indices(ins, true, 0);
    CHECK(none.empty(), "n=0 must return an empty result", "top indices");
}

// Group — NaN safety: under the only-< comparator a NaN score ties with
// everything, so a NaN node can never outrank a node with a strictly greater
// score; with the highest ids it falls through to the ascending-id tie break
// and lands last. The contract under test: never crash, always return.
void run_top_indices_nan() {
    inspect::Inspection ins;
    for (const std::uint64_t id : {std::uint64_t(1), std::uint64_t(2), std::uint64_t(3)}) {
        inspect::NodeInfo node;
        node.id = id;
        if (id == 1) {
            node.fidelity_norm = 0.5F;
        } else {
            node.fidelity_norm = std::numeric_limits<float>::quiet_NaN();
        }
        ins.nodes.push_back(std::move(node));
    }

    const std::vector<std::size_t> order = inspect::top_indices(ins, false, 3);
    CHECK(order.size() == 3, "NaN sort must still return every requested node", "top indices NaN");
    CHECK(order[0] == 0, "the only non-NaN fidelity node (id 1) must sort first",
          "top indices NaN");
    CHECK(order[1] == 1 && order[2] == 2, "NaN fidelity nodes must sort last by ascending id",
          "top indices NaN");

    inspect::Inspection all_nan;
    for (std::uint64_t id = 0; id < 4; ++id) {
        inspect::NodeInfo node;
        node.id = id;
        node.fidelity_norm = std::numeric_limits<float>::quiet_NaN();
        all_nan.nodes.push_back(std::move(node));
    }
    const std::vector<std::size_t> all_nan_order = inspect::top_indices(all_nan, false, 4);
    CHECK(all_nan_order.size() == 4, "all-NaN scores must not crash and must return every node",
          "top indices NaN");
}

// Group — node-only JSON with full_vectors=true must add own_embedding; the
// full_vectors=false case is pinned by run_json_node_only (line 313-314).
void run_json_node_only_full_vectors() {
    const core::Tree loaded = load_saved_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);

    const nlohmann::json j = nlohmann::json::parse(
        inspect::format_json(ins, /*full_vectors=*/true, std::optional<std::uint64_t>(3)));
    CHECK(j["node"]["own_embedding"].size() == 2,
          "node-only JSON with full vectors must expose own_embedding", "json node-only full");
    CHECK(std::fabs(j["node"]["own_embedding"][0].get<double>() - 0.2) < 1e-6,
          "gamma own_embedding[0] must be ~0.2", "json node-only full");
    CHECK(std::fabs(j["node"]["own_embedding"][1].get<double>() - 0.4) < 1e-6,
          "gamma own_embedding[1] must be ~0.4", "json node-only full");
}

void run_empty_tree() {
    const inspect::Inspection ins = inspect::load_inspection(core::Tree(), std::nullopt, true);
    CHECK(ins.node_count == 0, "empty tree must report 0 nodes", "empty tree");
    CHECK(ins.warnings.empty(), "empty tree must produce no warnings", "empty tree");
}

// ---------------------------------------------------------------------------
// Little-endian blob helpers mirroring the store's serialization
// (sqlite_tree_store.cpp): a u64 LE element count, then 4-byte LE IEEE-754
// floats — used to hand-write node rows with raw sqlite3 (group B).
// ---------------------------------------------------------------------------
void append_u64_le(std::vector<unsigned char> &out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<unsigned char>(v & 0xFFu));
        v >>= 8;
    }
}

void append_f32_le(std::vector<unsigned char> &out, float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<unsigned char>(bits & 0xFFu));
        bits >>= 8;
    }
}

std::vector<unsigned char> floats_blob(const std::vector<float> &floats) {
    std::vector<unsigned char> out;
    append_u64_le(out, static_cast<std::uint64_t>(floats.size()));
    for (const float f : floats) {
        append_f32_le(out, f);
    }
    return out;
}

std::string blob_hex(const std::vector<unsigned char> &bytes) {
    static const char *kHex = "0123456789ABCDEF";
    std::string out = "X'";
    for (const unsigned char b : bytes) {
        out.push_back(kHex[(b >> 4) & 0x0Fu]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    out += "'";
    return out;
}

// Minimal raw-sqlite3 writer that hand-builds corrupt dbs (group B) with the
// store's exact schema; every SQLite failure throws instead of being ignored.
class RawDb {
  public:
    explicit RawDb(const std::filesystem::path &path) {
        if (sqlite3_open(path.c_str(), &db_) != SQLITE_OK) {
            const std::string detail = db_ != nullptr ? sqlite3_errmsg(db_) : "open failed";
            if (db_ != nullptr) {
                sqlite3_close(db_);
                db_ = nullptr;
            }
            throw std::runtime_error("RawDb: cannot open db: " + detail);
        }
    }
    ~RawDb() {
        if (db_ != nullptr) {
            sqlite3_close(db_);
        }
    }
    RawDb(const RawDb &) = delete;
    RawDb &operator=(const RawDb &) = delete;

    void exec(const char *sql) {
        char *errmsg = nullptr;
        if (sqlite3_exec(db_, sql, nullptr, nullptr, &errmsg) != SQLITE_OK) {
            const std::string detail = errmsg != nullptr ? errmsg : "unknown error";
            if (errmsg != nullptr) {
                sqlite3_free(errmsg);
            }
            throw std::runtime_error("RawDb exec: " + detail);
        }
    }

  private:
    sqlite3 *db_{nullptr};
};

// The store's on-disk schema, verbatim (sqlite_tree_store.cpp::create_schema).
void create_store_schema(RawDb &db) {
    db.exec("CREATE TABLE nodes("
            "id INTEGER PRIMARY KEY, text TEXT NOT NULL, is_leaf INTEGER NOT NULL, "
            "fidelity BLOB NOT NULL, loss REAL NOT NULL, subtree_depth INTEGER NOT NULL, "
            "own_embedding BLOB NOT NULL);"
            "CREATE TABLE edges(parent_id INTEGER NOT NULL, child_id INTEGER NOT NULL, "
            "child_order INTEGER NOT NULL, PRIMARY KEY(parent_id, child_id));"
            "CREATE TABLE root(node_id INTEGER NOT NULL);");
}

void insert_node(RawDb &db, std::uint64_t id, const char *text, bool is_leaf,
                 const std::vector<float> &fidelity, double loss, std::uint64_t subtree_depth,
                 const std::vector<float> &own) {
    std::string sql = "INSERT INTO nodes(id, text, is_leaf, fidelity, loss, subtree_depth, "
                      "own_embedding) VALUES(" +
                      std::to_string(id) + ", '" + text + "', " + (is_leaf ? "1" : "0") + ", " +
                      blob_hex(floats_blob(fidelity)) + ", " + std::to_string(loss) + ", " +
                      std::to_string(subtree_depth) + ", " + blob_hex(floats_blob(own)) + ")";
    db.exec(sql.c_str());
}

void insert_edge(RawDb &db, std::uint64_t parent_id, std::uint64_t child_id,
                 std::uint64_t child_order) {
    std::string sql = "INSERT INTO edges(parent_id, child_id, child_order) VALUES(" +
                      std::to_string(parent_id) + ", " + std::to_string(child_id) + ", " +
                      std::to_string(child_order) + ")";
    db.exec(sql.c_str());
}

void insert_root(RawDb &db, std::uint64_t node_id) {
    db.exec(("INSERT INTO root(node_id) VALUES(" + std::to_string(node_id) + ")").c_str());
}

// True when any warning contains `needle`.
bool has_warning(const inspect::Inspection &ins, const std::string &needle) {
    for (const std::string &warning : ins.warnings) {
        if (warning.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// The health-flag tree under test:
//   root(0) internal loss 2.5 -> {1, 2}; node 1 internal fidelity {2.1, 0.1};
//   node 2 plain leaf.
core::Tree make_health_tree() {
    core::Tree t;

    core::Node n0;
    n0.text = "root";
    n0.is_leaf = false;
    n0.loss = 2.5F;
    t.add_node(std::move(n0));  // id 0

    core::Node n1;
    n1.text = "one";
    n1.is_leaf = false;
    n1.fidelity = {2.1F, 0.1F};
    t.add_node(std::move(n1));  // id 1

    core::Node n2;
    n2.text = "two";
    n2.is_leaf = true;
    t.add_node(std::move(n2));  // id 2

    t.node(0).child_ids = {1, 2};
    t.set_root(0);
    return t;
}

// Group A — health flags: loss/fidelity warnings and the zero-baseline no-NaN
// guard.
void run_health_warnings() {
    const TempDb db;
    {
        store::SqliteTreeStore writer(db.path);
        writer.save_tree(make_health_tree());
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();

    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);
    // Loss/fidelity warnings retired — health_tree loss 2.5 and fidelity 2.1 no longer warn.
    // Only faithfulness warnings remain; this tree has no dim mismatch or low faithfulness.
    CHECK(ins.warnings.empty(), "health tree must have no warnings (loss/fidelity retired)",
          "health warnings");
    CHECK(!has_warning(ins, "per-level loss"), "no per-level loss warning expected",
          "health warnings");
    CHECK(!has_warning(ins, "fidelity exceeds"), "no fidelity warning expected after retirement",
          "health warnings");
    CHECK(!has_warning(ins, "low faithfulness"), "no low faithfulness warning expected",
          "health warnings");

    const inspect::Inspection zero = inspect::load_inspection(loaded, std::nullopt, true);
    CHECK(zero.warnings.empty(), "second inspection must also have no warnings", "health warnings");
    CHECK(!has_warning(zero, "fidelity exceeds"),
          "zero fidelity baseline must suppress fidelity warnings (no NaN guard)",
          "health warnings");
    CHECK(!has_warning(zero, "faithfulness unknown"), "no dim mismatch expected",
          "health warnings");
}

// Group B1 — a hand-written cycle (0 -> 1 -> 0) must terminate with a warning.
void run_cycle_detection() {
    const TempDb db;
    {
        RawDb raw(db.path);
        create_store_schema(raw);
        insert_node(raw, 0, "a", true, {}, 0.0, 0, {});
        insert_node(raw, 1, "b", true, {}, 0.0, 0, {});
        insert_edge(raw, 0, 1, 0);
        insert_edge(raw, 1, 0, 0);
        insert_root(raw, 0);
    }

    store::SqliteTreeStore store(db.path);
    const core::Tree loaded = store.load_tree();
    const inspect::Inspection ins = inspect::load_inspection(loaded, std::nullopt, true);
    CHECK(ins.node_count == 2, "cycle walk must count both nodes and terminate", "corrupt cycle");
    CHECK(ins.warnings.size() == 1, "cycle db must warn exactly once", "corrupt cycle");
    CHECK(has_warning(ins, "[cycle] node 0 revisited"),
          "back edge 1->0 must be flagged as a revisit", "corrupt cycle");
}

// Group B2 — a missing root row must still walk node 0 and say so.
void run_missing_root_row() {
    const TempDb db;
    {
        RawDb raw(db.path);
        create_store_schema(raw);
        insert_node(raw, 0, "a", true, {}, 0.0, 0, {});
        insert_node(raw, 1, "b", true, {}, 0.0, 0, {});
        insert_edge(raw, 0, 1, 0);
        // deliberately no root row
    }

    store::SqliteTreeStore store(db.path);
    const core::Tree loaded = store.load_tree();
    const inspect::Inspection ins =
        inspect::load_inspection(loaded, std::nullopt, /*root_row_present=*/false);
    CHECK(ins.node_count == 2, "missing root row must still walk node 0 and its child",
          "corrupt missing root");
    CHECK(has_warning(ins, "no root row; walking from node 0"),
          "missing root row must be called out", "corrupt missing root");
}

// Group B3 — an edge to a missing node must throw std::out_of_range at LOAD
// time (load_tree translates stored ids and fails fast on a dangling
// reference), not load a tree with a dangling child for the walk to trip over.
void run_out_of_bounds_child() {
    const TempDb db;
    {
        RawDb raw(db.path);
        create_store_schema(raw);
        insert_node(raw, 0, "a", true, {}, 0.0, 0, {});
        insert_edge(raw, 0, 999, 0);
        insert_root(raw, 0);
    }

    store::SqliteTreeStore store(db.path);
    bool threw_out_of_range = false;
    try {
        (void)store.load_tree();
    } catch (const std::out_of_range &) {
        threw_out_of_range = true;
    }
    CHECK(threw_out_of_range, "an edge to a missing node must throw std::out_of_range at load",
          "corrupt oob child");
}

// Mutable argv array for parse_args: argv[0] is the program name (parse_args
// starts at index 1); the remaining entries are the flags under test.
struct Argv {
    std::vector<std::string> storage;
    std::vector<char *> argv;

    explicit Argv(std::vector<std::string> args) {
        storage.emplace_back("setr-inspect");
        storage.insert(storage.end(), args.begin(), args.end());
        argv.reserve(storage.size());
        // cppcheck-suppress constVariableReference -- data() must yield char* for the argv fixture
        for (std::string &s : storage) {
            argv.push_back(s.data());
        }
    }

    int argc() const { return static_cast<int>(argv.size()); }
    char **ptr() { return argv.data(); }
};

bool throws_invalid_argument(std::vector<std::string> args) {
    Argv argv(std::move(args));
    try {
        (void)inspect::parse_args(argv.argc(), argv.ptr());
        return false;
    } catch (const std::invalid_argument &) {
        return true;
    }
}

// Group C — parse_args unit cases and format_warnings.
void run_parse_args() {
    CHECK(throws_invalid_argument({}), "no --db must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", ""}), "empty --db value must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--json", "--flat"}),
          "--json + --flat must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--flat", "--top-loss", "2"}),
          "--flat + --top-loss must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--top-loss", "2", "--top-fidelity", "3"}),
          "--top-loss + --top-fidelity must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--top-loss", "2", "--top-faithfulness", "3"}),
          "--top-loss + --top-faithfulness must throw", "parse args");
    CHECK(
        throws_invalid_argument({"--db", "x.db", "--top-fidelity", "2", "--top-faithfulness", "3"}),
        "--top-fidelity + --top-faithfulness must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--json", "--top-faithfulness", "2"}),
          "--json + --top-faithfulness must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--flat", "--top-faithfulness", "2"}),
          "--flat + --top-faithfulness must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--full-vectors"}),
          "--full-vectors without --json must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--node", "3", "--full-vectors"}),
          "--node + --full-vectors must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--node", "3", "--top-loss", "2"}),
          "--node + --top-loss must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--node", "3", "--top-fidelity", "2"}),
          "--node + --top-fidelity must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--node", "3", "--top-faithfulness", "2"}),
          "--node + --top-faithfulness must throw", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--top-loss", "0"}),
          "--top-loss 0 must throw (min 1)", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--top-fidelity", "0"}),
          "--top-fidelity 0 must throw (min 1)", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--top-faithfulness", "0"}),
          "--top-faithfulness 0 must throw (min 1)", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--truncate", "99999999999999999999"}),
          "--truncate overflow must throw (ERANGE)", "parse args");
    CHECK(throws_invalid_argument({"--db", "x.db", "--bogus"}), "unknown flag must throw",
          "parse args");

    {
        Argv argv({"--db", "x.db", "--json"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.json, "--json must parse with json=true", "parse args");
    }
    {
        Argv argv({"--db", "x.db", "--node", "5", "--json", "--truncate", "0"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.node_id.has_value() && *opts.node_id == 5, "--node 5 must parse", "parse args");
        CHECK(opts.json, "--json must parse", "parse args");
        CHECK(opts.truncate == 0, "--truncate 0 must parse (truncation disabled)", "parse args");
    }
    {
        Argv argv({"--db", "x.db", "--flat", "--truncate", "10"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.flat, "--flat must parse", "parse args");
        CHECK(opts.truncate == 10, "--truncate 10 must parse", "parse args");
    }
    {
        Argv argv({"--help"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.help, "--help must parse with help=true", "parse args");
    }
    {
        Argv argv({"--db", "x.db", "--top-faithfulness", "5"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.top_faithfulness.has_value() && *opts.top_faithfulness == 5,
              "--top-faithfulness 5 must parse", "parse args");
    }
    {
        Argv argv({"--db", "x.db", "--top-fidelity", "7"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.top_fidelity.has_value() && *opts.top_fidelity == 7,
              "--top-fidelity 7 must parse", "parse args");
    }
    {
        // The three top flags are pairwise mutually exclusive — already pinned above,
        // but also ensure the triple combination throws.
        CHECK(throws_invalid_argument({"--db", "x.db", "--top-loss", "1", "--top-fidelity", "1",
                                       "--top-faithfulness", "1"}),
              "all three top flags together must throw", "parse args");
    }
}

// Group — host-mode CLI surface: positional "host", --port/--no-open, and the
// formatting-flag rejection.
void run_parse_args_host() {
    {
        Argv argv({"--db", "x.db", "host"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.host, "positional 'host' must set host=true", "parse args host");
        CHECK(opts.port == 8123, "default port must be 8123", "parse args host");
        CHECK(opts.open_browser, "browser opening must default to true", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--port", "9000"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.host && opts.port == 9000, "--port 9000 must parse into port",
              "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--no-open"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.host && !opts.open_browser, "--no-open must set open_browser=false",
              "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--port", "0"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.host && opts.port == 0, "--port 0 must be accepted", "parse args host");
    }
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--json"}), "host + --json must throw",
          "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--flat"}), "host + --flat must throw",
          "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--node", "3"}),
          "host + --node must throw", "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--top-loss", "2"}),
          "host + --top-loss must throw", "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--top-fidelity", "2"}),
          "host + --top-fidelity must throw", "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--top-faithfulness", "2"}),
          "host + --top-faithfulness must throw", "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--truncate", "10"}),
          "host + --truncate must throw", "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--port", "70000"}),
          "--port 70000 must throw (> 65535)", "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--port", "-1"}),
          "negative --port must throw", "parse args host");
    CHECK(throws_invalid_argument({"--db", "x.db", "--port", "abc"}),
          "non-numeric --port must throw", "parse args host");

    {
        Argv argv({"--db", "x.db", "serve"});
        bool threw = false;
        std::string message;
        try {
            (void)inspect::parse_args(argv.argc(), argv.ptr());
        } catch (const std::invalid_argument &e) {
            threw = true;
            message = e.what();
        }
        CHECK(threw && message.find("unknown argument: serve") != std::string::npos,
              "unknown positional must name the argument in its message", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--json"});
        bool threw = false;
        std::string message;
        try {
            (void)inspect::parse_args(argv.argc(), argv.ptr());
        } catch (const std::invalid_argument &e) {
            threw = true;
            message = e.what();
        }
        CHECK(threw && message.find("option --json cannot be combined with host mode") !=
                           std::string::npos,
              "host + --json message must name the offending flag", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--top-fidelity", "2"});
        bool threw = false;
        std::string message;
        try {
            (void)inspect::parse_args(argv.argc(), argv.ptr());
        } catch (const std::invalid_argument &e) {
            threw = true;
            message = e.what();
        }
        CHECK(threw && message.find("option --top-fidelity cannot be combined with host mode") !=
                           std::string::npos,
              "host + --top-fidelity message must name the offending flag", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--top-faithfulness", "2"});
        bool threw = false;
        std::string message;
        try {
            (void)inspect::parse_args(argv.argc(), argv.ptr());
        } catch (const std::invalid_argument &e) {
            threw = true;
            message = e.what();
        }
        CHECK(threw &&
                  message.find("option --top-faithfulness cannot be combined with host mode") !=
                      std::string::npos,
              "host + --top-faithfulness message must name the offending flag", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--full-vectors"});
        bool threw = false;
        std::string message;
        try {
            (void)inspect::parse_args(argv.argc(), argv.ptr());
        } catch (const std::invalid_argument &e) {
            threw = true;
            message = e.what();
        }
        CHECK(threw && message.find("option --full-vectors cannot be combined with host mode") !=
                           std::string::npos,
              "host + --full-vectors (without --json) must name --full-vectors", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--json", "--full-vectors"});
        bool threw = false;
        std::string message;
        try {
            (void)inspect::parse_args(argv.argc(), argv.ptr());
        } catch (const std::invalid_argument &e) {
            threw = true;
            message = e.what();
        }
        CHECK(threw && message.find("option --json cannot be combined with host mode") !=
                           std::string::npos,
              "host + --json + --full-vectors must name --json (checked first)", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "--port", "9000"});
        bool threw = false;
        std::string message;
        try {
            (void)inspect::parse_args(argv.argc(), argv.ptr());
        } catch (const std::invalid_argument &e) {
            threw = true;
            message = e.what();
        }
        CHECK(threw && message.find("option --port requires host mode") != std::string::npos,
              "--port without host must fail loud", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "--no-open"});
        bool threw = false;
        std::string message;
        try {
            (void)inspect::parse_args(argv.argc(), argv.ptr());
        } catch (const std::invalid_argument &e) {
            threw = true;
            message = e.what();
        }
        CHECK(threw && message.find("option --no-open requires host mode") != std::string::npos,
              "--no-open without host must fail loud", "parse args host");
    }
    {
        Argv argv({"--db", "x.db", "host", "--port", "65535"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.host && opts.port == 65535, "--port 65535 must be accepted in host mode",
              "parse args host");
    }
    CHECK(throws_invalid_argument({"--db", "x.db", "host", "--port", "65536"}),
          "--port 65536 must throw (> 65535)", "parse args host");
}

void run_format_warnings() {
    inspect::Inspection quiet;
    CHECK(inspect::format_warnings(quiet).empty(), "no warnings must format to empty output",
          "format warnings");

    inspect::Inspection ins;
    ins.warnings = {"node 0 per-level loss exceeds 2.0x loss baseline"};
    const std::string text = inspect::format_warnings(ins);
    const std::vector<std::string> lines = non_empty_lines(text);
    CHECK(lines.size() == 2, "warnings block must be header + one line per warning",
          "format warnings");
    CHECK(lines[0] == "warnings:", "warnings block must open with 'warnings:'", "format warnings");
    CHECK(lines[1] == "  node 0 per-level loss exceeds 2.0x loss baseline",
          "each warning must be indented by two spaces", "format warnings");
}

// Group — faithfulness semantics: leaf 100, fid empty =>100, zero-norm =>100,
// r<eps unknown, dim mismatch => unknown + warning, low <50 warning.
void run_faithfulness_semantics() {
    // leaf with empty fidelity => 100
    {
        core::Tree t;
        core::Node n;
        n.text = "leaf";
        n.is_leaf = true;
        n.fidelity = {};
        n.own_embedding = make_emb({1.0F, 0.0F});
        t.add_node(std::move(n));
        t.set_root(0);
        const inspect::Inspection ins = inspect::load_inspection(t, std::nullopt, true);
        CHECK(ins.nodes.size() == 1, "single leaf must have one node", "faith leaf 100");
        CHECK(ins.nodes[0].faithfulness.has_value() && *ins.nodes[0].faithfulness == 100,
              "empty fidelity must be 100% faithfulness", "faith leaf 100");
        CHECK(!has_warning(ins, "faithfulness"), "empty fidelity leaf must not warn",
              "faith leaf 100");
    }
    // fid empty =>100 even for internal
    {
        core::Tree t;
        core::Node n;
        n.text = "internal empty fid";
        n.is_leaf = false;
        n.fidelity = {};
        n.own_embedding = make_emb({0.5F, 0.25F});
        t.add_node(std::move(n));
        t.set_root(0);
        const inspect::Inspection ins = inspect::load_inspection(t, std::nullopt, true);
        CHECK(ins.nodes[0].faithfulness.has_value() && *ins.nodes[0].faithfulness == 100,
              "empty fidelity internal must be 100%", "faith empty fid");
    }
    // zero-norm fidelity =>100
    {
        core::Tree t;
        core::Node n;
        n.text = "zero fid";
        n.is_leaf = false;
        n.fidelity = {0.0F, 0.0F};
        n.own_embedding = make_emb({1.0F, 0.0F});
        t.add_node(std::move(n));
        t.set_root(0);
        const inspect::Inspection ins = inspect::load_inspection(t, std::nullopt, true);
        CHECK(ins.nodes[0].faithfulness.has_value() && *ins.nodes[0].faithfulness == 100,
              "zero-norm fidelity must be 100%", "faith zero fid");
    }
    // r<eps unknown (centroid near zero) — distinct from dim mismatch
    {
        core::Tree t;
        core::Node n;
        n.text = "diverse";
        n.is_leaf = false;
        n.fidelity = {-1.0F, 0.0F};
        n.own_embedding = make_emb({1.0F, 0.0F});
        t.add_node(std::move(n));
        t.set_root(0);
        const inspect::Inspection ins = inspect::load_inspection(t, std::nullopt, true);
        CHECK(!ins.nodes[0].faithfulness.has_value(),
              "r<eps diverse root must be unknown (nullopt)", "faith r<eps");
        CHECK(!has_warning(ins, "low faithfulness"),
              "unknown faithfulness must not trigger low warning", "faith r<eps");
        CHECK(!has_warning(ins, "dim mismatch"), "r<eps unknown must not be dim mismatch warning",
              "faith r<eps");
    }
    // dim mismatch => unknown + distinct warning
    {
        core::Tree t;
        core::Node n;
        n.text = "mismatch";
        n.is_leaf = false;
        n.fidelity = {0.5F};
        n.own_embedding = make_emb({1.0F, 0.0F});
        t.add_node(std::move(n));
        t.set_root(0);
        const inspect::Inspection ins = inspect::load_inspection(t, std::nullopt, true);
        CHECK(!ins.nodes[0].faithfulness.has_value(), "dim mismatch must be unknown",
              "faith dim mismatch");
        CHECK(has_warning(ins, "faithfulness unknown (embedding/fidelity dim mismatch)"),
              "dim mismatch must emit distinct warning", "faith dim mismatch");
        CHECK(ins.warnings.size() == 1 && ins.warnings[0].find("node 0") != std::string::npos,
              "dim mismatch warning must name node 0", "faith dim mismatch");
    }
    // low faithfulness <50 warning emitted
    {
        core::Tree t;
        core::Node root;
        root.text = "root";
        root.is_leaf = false;
        root.fidelity = {0.1F, 0.1F};
        root.own_embedding = make_emb({0.5F, 0.25F});
        root.subtree_depth = 1;
        t.add_node(std::move(root));  // id 0
        core::Node low;
        low.text = "low";
        low.is_leaf = true;
        low.fidelity = {-1.0F, 1.0F};
        low.own_embedding = make_emb({1.0F, 0.0F});
        low.subtree_depth = 0;
        t.add_node(std::move(low));  // id 1
        t.node(0).child_ids = {1};
        t.set_root(0);
        const inspect::Inspection ins = inspect::load_inspection(t, std::nullopt, true);
        const inspect::NodeInfo *info = nullptr;
        for (const auto &ni : ins.nodes) {
            if (ni.id == 1) {
                info = &ni;
            }
        }
        CHECK(info != nullptr && info->faithfulness.has_value() && *info->faithfulness == 0,
              "orthogonal drift must be 0% faithfulness", "faith low");
        CHECK(has_warning(ins, "node 1 low faithfulness 0%"), "low faithfulness must warn",
              "faith low");
    }
}

// Group — warning ordering pin: per-node id order faithfulness-only.
void run_warning_ordering() {
    core::Tree t;
    core::Node n0;
    n0.text = "root";
    n0.is_leaf = false;
    n0.loss = 5.0F;
    n0.subtree_depth = 1;
    n0.fidelity = {0.1F, 0.1F};
    n0.own_embedding = make_emb({0.5F, 0.25F});
    t.add_node(std::move(n0));  // 0
    core::Node n1;
    n1.text = "mismatch one";
    n1.is_leaf = true;
    n1.loss = 0.1F;
    n1.subtree_depth = 0;
    n1.fidelity = {0.5F};
    n1.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(n1));  // 1
    core::Node n2;
    n2.text = "low faith";
    n2.is_leaf = true;
    n2.loss = 0.1F;
    n2.subtree_depth = 0;
    n2.fidelity = {-1.0F, 1.0F};
    n2.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(n2));  // 2
    core::Node n3;
    n3.text = "low faith 32";
    n3.is_leaf = true;
    n3.loss = 0.1F;
    n3.subtree_depth = 0;
    n3.fidelity = {0.0F, 3.0F};
    n3.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(n3));  // 3
    core::Node n4;
    n4.text = "mismatch two";
    n4.is_leaf = true;
    n4.loss = 0.1F;
    n4.subtree_depth = 0;
    n4.fidelity = {0.7F};
    n4.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(n4));  // 4
    t.node(0).child_ids = {1, 2, 3, 4};
    t.set_root(0);
    const inspect::Inspection ins = inspect::load_inspection(t, std::nullopt, true);
    CHECK(ins.warnings.size() == 4, "warning ordering tree must have 4 warnings",
          "warning ordering");
    CHECK(ins.warnings[0] == "node 1 faithfulness unknown (embedding/fidelity dim mismatch)",
          "node1 mismatch must be first", "warning ordering");
    CHECK(ins.warnings[1] == "node 2 low faithfulness 0%", "node2 low must be second",
          "warning ordering");
    CHECK(ins.warnings[2] == "node 3 low faithfulness 32%", "node3 low must be third",
          "warning ordering");
    CHECK(ins.warnings[3] == "node 4 faithfulness unknown (embedding/fidelity dim mismatch)",
          "node4 mismatch must be fourth", "warning ordering");
}

// Group — top faithfulness ordering: lowest first, unknown last, id tie-break.
void run_top_faithfulness() {
    inspect::Inspection ins;
    auto make_info = [](std::uint64_t id, std::optional<int> faith) {
        inspect::NodeInfo info;
        info.id = id;
        info.faithfulness = faith;
        info.loss = 0.0F;
        info.fidelity_norm = 0.0F;
        return info;
    };
    ins.nodes.push_back(make_info(5, 10));
    ins.nodes.push_back(make_info(2, 90));
    ins.nodes.push_back(make_info(7, std::nullopt));
    ins.nodes.push_back(make_info(3, 10));
    const std::vector<std::size_t> order =
        inspect::top_indices(ins, inspect::TopBy::Faithfulness, 4);
    CHECK(order.size() == 4, "top faithfulness must return 4", "top faithfulness");
    CHECK(ins.nodes[order[0]].id == 3 && ins.nodes[order[0]].faithfulness == 10,
          "lowest faithfulness tie must order by id ascending (3 before 5)", "top faithfulness");
    CHECK(ins.nodes[order[1]].id == 5, "second lowest must be id5", "top faithfulness");
    CHECK(ins.nodes[order[2]].id == 2, "third must be id2 (90)", "top faithfulness");
    CHECK(ins.nodes[order[3]].id == 7 && !ins.nodes[order[3]].faithfulness.has_value(),
          "unknown must be last", "top faithfulness");
    const std::vector<std::size_t> top2 =
        inspect::top_indices(ins, inspect::TopBy::Faithfulness, 2);
    CHECK(top2.size() == 2 && ins.nodes[top2[0]].id == 3 && ins.nodes[top2[1]].id == 5,
          "top2 must be the two lowest", "top faithfulness n=2");
    const std::string top_text = inspect::format_top(ins, inspect::TopBy::Faithfulness, 2, 0);
    CHECK(top_text.find("top 2 by faithfulness:") != std::string::npos,
          "format_top header must name faithfulness", "top faithfulness");
    CHECK(top_text.find("[3]") != std::string::npos && top_text.find("[5]") != std::string::npos,
          "format_top must list lowest faithfulness nodes", "top faithfulness");
    // format_top via old bool overload must still work for loss/fidelity, but faithfulness
    // via TopBy is the new seam — the CLI/host asymmetry (always lowest-first) is
    // intentional; the web Flat table allows asc/desc toggle (null last either way).
}

// Group — format faithfulness: format_row, format_node_text, format_json int|null.
void run_format_faithfulness() {
    inspect::Inspection ins;
    inspect::NodeInfo known;
    known.id = 42;
    known.is_leaf = false;
    known.loss = 0.5F;
    known.fidelity_norm = 0.3F;
    known.faithfulness = 84;
    known.depth = 1;
    known.arity = 2;
    known.text = "hello world";
    known.embedding_dim = 2;
    known.embedding_head = {0.1F, 0.2F};
    known.fidelity = {0.1F, 0.2F};
    known.child_ids = {1, 2};
    known.subtree_depth = 1;
    known.parent = 0;
    ins.nodes.push_back(known);
    inspect::NodeInfo unknown;
    unknown.id = 99;
    unknown.is_leaf = true;
    unknown.loss = 0.1F;
    unknown.fidelity_norm = 0.1F;
    unknown.faithfulness = std::nullopt;
    unknown.depth = 0;
    unknown.arity = 0;
    unknown.text = "unknown node";
    ins.nodes.push_back(unknown);
    ins.node_count = 2;
    ins.root_id = 42;
    const std::string flat = inspect::format_flat(ins, 0);
    CHECK(flat.find("faith=84%") != std::string::npos,
          "format_row must contain faith=XX% when known", "format faithfulness");
    CHECK(flat.find("faith=unknown") != std::string::npos,
          "format_row must contain faith=unknown when nullopt", "format faithfulness");
    const std::string dump = inspect::format_dump(ins, 0);
    CHECK(dump.find("faith=84%") != std::string::npos, "format_dump must contain faith=XX%",
          "format faithfulness");
    CHECK(dump.find("faith=unknown") != std::string::npos, "format_dump must contain faith=unknown",
          "format faithfulness");
    const std::string node_known = inspect::format_node_text(ins, 42);
    CHECK(node_known.find("faithfulness: 84%") != std::string::npos,
          "format_node_text must contain faithfulness: XX% when known", "format faithfulness");
    const std::string node_unknown = inspect::format_node_text(ins, 99);
    CHECK(node_unknown.find("faithfulness: unknown") != std::string::npos,
          "format_node_text must contain faithfulness: unknown when nullopt",
          "format faithfulness");
    const nlohmann::json j = nlohmann::json::parse(inspect::format_json(ins, false, std::nullopt));
    CHECK(j["nodes"].size() == 2, "json nodes size must be 2", "format faithfulness json");
    CHECK(j["nodes"][0]["faithfulness"].get<int>() == 84,
          "json faithfulness must be int when known", "format faithfulness json");
    CHECK(j["nodes"][1]["faithfulness"].is_null(), "json faithfulness must be null when unknown",
          "format faithfulness json");
    const nlohmann::json j_node = nlohmann::json::parse(inspect::format_json(ins, false, 42));
    CHECK(j_node["node"]["faithfulness"].get<int>() == 84,
          "node-only json faithfulness must be int", "format faithfulness json");
    const nlohmann::json j_node_unknown =
        nlohmann::json::parse(inspect::format_json(ins, false, 99));
    CHECK(j_node_unknown["node"]["faithfulness"].is_null(), "node-only json unknown must be null",
          "format faithfulness json");
}

}  // namespace

// cppcheck-suppress throwInEntryPoint -- failing CHECK throws; terminate is the fail-fast signal
int main() {  // NOLINT(bugprone-exception-escape)
    run_summary_counts();
    run_dump_format();
    run_node_text();
    run_unknown_node_throws();
    run_json_node_only();
    run_json_all_nodes();
    run_full_vectors_full_dim();
    run_flat_order();
    run_top_loss();
    run_top_indices();
    run_top_indices_nan();
    run_json_node_only_full_vectors();
    run_empty_tree();
    run_health_warnings();
    run_cycle_detection();  // cppcheck-suppress throwInEntryPoint -- failing CHECK throws;
                            // terminate is the fail-fast signal
    run_missing_root_row();
    run_out_of_bounds_child();
    run_parse_args();
    run_parse_args_host();
    run_format_warnings();
    run_faithfulness_semantics();
    run_warning_ordering();
    run_top_faithfulness();
    run_format_faithfulness();

    if (g_failures == 0) {
        std::printf("setr-inspect-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-inspect-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
