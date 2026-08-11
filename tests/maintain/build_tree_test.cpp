// build_tree tests (slice 4f) — the deterministic initial-build pipeline
// (ADR-0004 §2a-§2b, ADR-0006 §4/§7): exact-kNN + Leiden + small-community
// merge + arity-cap enforcement, bottom-up offset-aware summarization, and the
// INSIDE persistence of the full arena.
//
// Zero-dependency assert harness (mirrors the other maintain tests): CHECK macro
// + main returning failure. A FakeEmbedder (map overrides + deterministic
// FNV-1a-hash-seeded fallback, plus an embed counter) supplies 2-dim coordinates
// so every mean/cosine is hand-computable; a scripted FakeLLM with the default
// in-budget draft "ok" stands in for the Target LLM. Persistence cases drive the
// REAL SqliteTreeStore against a temp file; a NoopTreeStore absorbs saves
// elsewhere. Every text that flows through embed() (leaf texts AND draft texts)
// carries an explicit override.

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/fidelity.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/core/tree_store.hpp"
#include "tree_rag/maintain/build_tree.hpp"
#include "tree_rag/maintain/target_llm.hpp"
#include "tree_rag/store/sqlite_tree_store.hpp"

namespace core = tree_rag::core;
namespace maintain = tree_rag::maintain;
namespace store = tree_rag::store;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            ++g_failures;                                                               \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                    \
        }                                                                               \
    } while (0)

// Floating-point equality within an explicit tolerance (binary-exact dyadic
// coordinates used in the hand-computed expectations stay well inside this).
constexpr double kTol = 1e-4;

// -----------------------------------------------------------------------------------
// Test doubles
// -----------------------------------------------------------------------------------

// A dimension-stable embedder for the maintenance path: explicit `overrides` for
// the assertion texts whose coordinates a test controls, otherwise a
// deterministic FNV-1a-hash-seeded vector in [-1, 1) so nothing degenerates to
// all-zeros. `embed_count()` exposes how many texts the pipeline embedded — the
// 0-leaf build must embed nothing.
class FakeEmbedder : public core::Embedder {
   public:
    explicit FakeEmbedder(std::size_t dim) : dim_(dim) {}

    std::size_t dim() const override { return dim_; }

    std::vector<float> embed(std::string_view text) const override {
        ++embed_count_;
        const std::string key(text);
        const auto it = overrides.find(key);
        if (it != overrides.end()) {
            return it->second;
        }
        std::uint64_t h = 1469598103934665603ULL;
        for (const char c : key) {
            h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
            h *= 1099511628211ULL;
        }
        std::vector<float> v(dim_, 0.0F);
        for (std::size_t i = 0; i < dim_; ++i) {
            h = h * 6364136223846793005ULL + 1442695040888963407ULL;
            const std::uint64_t lane = (h >> 33) % 2000;
            v[i] = static_cast<float>(static_cast<int>(lane) - 1000) / 1000.0F;
        }
        return v;
    }

    std::size_t embed_count() const { return embed_count_.load(); }

    // text -> exact embedding. An override MAY return a wrong-size vector; that is the
    // embedder-contract corruption the fail-fast tests rely on. Not safe to mutate
    // concurrently: embed() reads this map without a lock.
    std::map<std::string, std::vector<float>> overrides;

   private:
    std::size_t dim_;
    mutable std::atomic<std::size_t> embed_count_{0};
};

// A scripted TargetLLM: call i returns script[i]; a call past the end of the
// script falls back to the short in-budget default draft "ok" (a test that
// overshoots the intended call count degrades gracefully instead of throwing).
// Every request is copied so the tests can assert prompt shape and call order.
class FakeLLM : public maintain::TargetLLM {
   public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}

    maintain::ChatResult complete(const maintain::ChatParams& params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }

    std::size_t call_count() const { return call_count_.load(); }
    // Copies of every request, in call order, taken under the same lock that
    // guards complete()'s push (by value: a copy is the safe surface).
    std::vector<maintain::ChatParams> requests() const {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        return requests_;
    }

    // How many scripted responses remain unconsumed (0 once the script is spent).
    std::size_t remaining() const {
        return (call_count_ < script_.size()) ? script_.size() - call_count_ : 0;
    }

   private:
    std::vector<std::string> script_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

// A TreeStore that absorbs saves without persisting — the abstract-interface
// test double for every case where persistence is not the thing under test.
class NoopTreeStore : public core::TreeStore {
   public:
    void save_tree(const core::Tree&) override {}
    core::Tree load_tree() const override {
        throw std::runtime_error("NoopTreeStore: load_tree unsupported in this test");
    }
    void save_calibration_baselines(float, float) override {}
    std::pair<float, float> load_calibration_baselines() const override {
        return {1.0F, 1.0F};
    }
};

// A unique temp DB path under the system temp dir; removed on destruction
// (mirrors tests/store/sqlite_tree_store_test.cpp).
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name =
            "tree_rag_build_tree_test_" +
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

// -----------------------------------------------------------------------------------
// Harness helpers
// -----------------------------------------------------------------------------------

bool floats_approx(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) > kTol) {
            return false;
        }
    }
    return true;
}

std::size_t node_count(const core::Tree& t) {
    std::size_t n = 0;
    while (true) {
        try {
            (void)t.node(static_cast<core::NodeId>(n));
            ++n;
        } catch (const std::out_of_range&) {
            break;
        }
    }
    return n;
}

// The set of nodes reachable from the root by child_id traversal.
std::vector<bool> reachable_from_root(const core::Tree& t) {
    const std::size_t n = node_count(t);
    std::vector<bool> seen(n, false);
    std::vector<core::NodeId> stack{t.root()};
    while (!stack.empty()) {
        const core::NodeId id = stack.back();
        stack.pop_back();
        const std::size_t idx = static_cast<std::size_t>(id);
        if (idx >= n || seen[idx]) {
            continue;
        }
        seen[idx] = true;
        for (const core::NodeId child : t.node(id).child_ids) {
            stack.push_back(child);
        }
    }
    return seen;
}

// True when exactly `leaf_count` leaf nodes are reachable from the root (the
// built arena's only leaves are the input leaves, so this proves every input
// leaf is reachable and no other leaf exists).
bool all_leaves_reachable(const core::Tree& t, std::size_t leaf_count) {
    const std::vector<bool> seen = reachable_from_root(t);
    std::size_t leaves_seen = 0;
    for (std::size_t i = 0; i < seen.size(); ++i) {
        if (seen[i] && t.node(static_cast<core::NodeId>(i)).is_leaf) {
            ++leaves_seen;
        }
    }
    return leaves_seen == leaf_count;
}

// True when every non-root node appears in exactly one parent's child list
// (total child references == node_count - 1): no orphaned, no double-parented
// nodes.
bool no_orphan(const core::Tree& t) {
    const std::size_t n = node_count(t);
    std::size_t total_children = 0;
    for (std::size_t i = 0; i < n; ++i) {
        total_children += t.node(static_cast<core::NodeId>(i)).child_ids.size();
    }
    return total_children == n - 1;
}

// True when every input leaf (arena ids 0..leaf_count-1) appears in exactly one
// parent's child list.
bool leaves_covered_exactly_once(const core::Tree& t, std::size_t leaf_count) {
    const std::size_t n = node_count(t);
    std::size_t references = 0;
    for (std::size_t i = 0; i < n; ++i) {
        for (const core::NodeId child : t.node(static_cast<core::NodeId>(i)).child_ids) {
            if (static_cast<std::size_t>(child) < leaf_count) {
                ++references;
            }
        }
    }
    return references == leaf_count;
}

// Fail-fast assertions: a call that throws the expected exception type returns
// true; any OTHER exception type propagates (a wrong-type throw is a loud test
// failure).
bool throws_logic_error(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

bool throws_invalid_argument(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------------
// (1) zero_leaves: an empty build — no embedding, no LLM call, an empty arena
// persisted (load_tree reports it loudly).
// -----------------------------------------------------------------------------------
void run_zero_leaves() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        FakeLLM llm({});

        const maintain::BuildResult res =
            maintain::build_tree({}, emb, llm, store, maintain::BuildOptions{});

        CHECK(res.tree.empty(), "zero leaves must return an empty tree", "zero");
        CHECK(res.root == 0, "the empty build's root id must be 0", "zero");
        CHECK(llm.call_count() == 0, "zero leaves must never call the LLM", "zero");
        CHECK(emb.embed_count() == 0, "zero leaves must never embed", "zero");
    }

    store::SqliteTreeStore reader(db.path);
    bool threw = false;
    try {
        (void)reader.load_tree();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "the empty build must persist an empty set (load_tree throws)", "zero");
}

// -----------------------------------------------------------------------------------
// (2) one_leaf: a single atomic assertion becomes the leaf root — no LLM call,
// zero fidelity/loss, depth 0, persisted as 1 node.
// -----------------------------------------------------------------------------------
void run_one_leaf() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        emb.overrides["solo"] = {1.0F, 0.0F};
        FakeLLM llm({});

        const maintain::BuildResult res = maintain::build_tree(
            {maintain::LeafInput{"solo"}}, emb, llm, store, maintain::BuildOptions{});

        CHECK(res.root == 0, "the single leaf must be the root (id 0)", "one");
        CHECK(node_count(res.tree) == 1, "one leaf must produce exactly one node", "one");
        const core::Node& n = res.tree.node(res.root);
        CHECK(n.is_leaf, "the single node must be a leaf", "one");
        CHECK(n.text == "solo", "the leaf must carry the input text", "one");
        CHECK(floats_approx(n.fidelity, {0.0F, 0.0F}) && n.loss == 0.0F,
              "the single leaf must be zero fidelity/loss", "one");
        CHECK(n.subtree_depth == 0, "a leaf's subtree depth must be 0", "one");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the single-leaf arena", "one");
        CHECK(llm.call_count() == 0, "one leaf must never call the LLM", "one");
        CHECK(emb.embed_count() == 1, "one leaf must embed exactly once", "one");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 1, "the single-leaf build must round-trip as 1 node", "one");
}

// -----------------------------------------------------------------------------------
// (3) three_leaves_single_root: three identical leaves merge into ONE internal
// root with exactly one draft.
// -----------------------------------------------------------------------------------
void run_three_leaves_single_root() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        for (const char* t : {"L1", "L2", "L3"}) {
            emb.overrides[t] = {1.0F, 0.0F};
        }
        emb.overrides["root draft"] = {1.0F, 0.0F};
        FakeLLM llm({"root draft"});

        const maintain::BuildResult res = maintain::build_tree(
            {maintain::LeafInput{"L1"}, maintain::LeafInput{"L2"},
             maintain::LeafInput{"L3"}},
            emb, llm, store, maintain::BuildOptions{});

        CHECK(node_count(res.tree) == 4, "3 leaves + 1 root must be 4 nodes", "three");
        CHECK(!res.tree.node(res.root).is_leaf, "the root must be internal", "three");
        CHECK(res.tree.node(res.root).child_ids == std::vector<core::NodeId>({0, 1, 2}),
              "the root must hold exactly the three leaves in order", "three");
        CHECK(res.tree.node(res.root).text == "root draft",
              "the root's summary must be the single scripted draft", "three");
        CHECK(llm.call_count() == 1, "three identical leaves need exactly one draft", "three");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the 4-node arena", "three");
        CHECK(res.tree.node(res.root).subtree_depth == 1,
              "the root's subtree depth must be 1 (leaves below)", "three");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 4, "the 4-node build must round-trip", "three");
}

// -----------------------------------------------------------------------------------
// (4) two_clusters_multi_level: two orthogonal clusters (a1..a6 at [1,0],
// b1..b6 at [0,1]) produce two level-1 parents plus a root over them.
// -----------------------------------------------------------------------------------
void run_two_clusters_multi_level() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        std::vector<maintain::LeafInput> leaves;
        for (int i = 1; i <= 6; ++i) {
            const std::string t = "a" + std::to_string(i);
            emb.overrides[t] = {1.0F, 0.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        for (int i = 1; i <= 6; ++i) {
            const std::string t = "b" + std::to_string(i);
            emb.overrides[t] = {0.0F, 1.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        emb.overrides["dA"] = {1.0F, 0.0F};
        emb.overrides["dB"] = {0.0F, 1.0F};
        emb.overrides["dRoot"] = {0.5F, 0.5F};
        FakeLLM llm({"dA", "dB", "dRoot"});

        maintain::BuildOptions opts;
        opts.resolution = 1.0F;
        opts.min_comm_size = 4;
        opts.k_neighbors = 32;  // >= 11 -> complete graph on positive-sim pairs
        opts.arity_cap = 7;

        const maintain::BuildResult res = maintain::build_tree(leaves, emb, llm, store, opts);

        const core::NodeId root = res.root;
        CHECK(node_count(res.tree) == 15,
              "12 leaves + 2 level-1 + 1 root must be 15 nodes", "clusters");
        CHECK(llm.call_count() == 3 && llm.remaining() == 0,
              "the two cluster drafts + the root draft must be consumed exactly",
              "clusters");
        CHECK(res.tree.node(root).child_ids == std::vector<core::NodeId>({12, 13}),
              "the root must hold the two level-1 nodes in creation order", "clusters");
        CHECK(res.tree.node(12).child_ids == std::vector<core::NodeId>({0, 1, 2, 3, 4, 5}),
              "the first level-1 node must hold the [1,0] cluster", "clusters");
        CHECK(res.tree.node(13).child_ids == std::vector<core::NodeId>({6, 7, 8, 9, 10, 11}),
              "the second level-1 node must hold the [0,1] cluster", "clusters");
        CHECK(res.tree.node(12).text == "dA" && res.tree.node(13).text == "dB" &&
                  res.tree.node(root).text == "dRoot",
              "each internal node must carry its own draft text", "clusters");

        std::size_t max_children = 0;
        for (std::size_t i = 0; i < node_count(res.tree); ++i) {
            const core::Node& node = res.tree.node(static_cast<core::NodeId>(i));
            if (!node.is_leaf) {
                max_children = std::max(max_children, node.child_ids.size());
            }
        }
        CHECK(max_children <= 7, "every internal node must respect the arity cap",
              "clusters");
        CHECK(all_leaves_reachable(res.tree, 12),
              "all 12 leaves must be reachable from the root", "clusters");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the built arena", "clusters");
        CHECK(res.tree.node(root).subtree_depth == 2,
              "the root's subtree depth must be 2 (root -> level-1 -> leaves)",
              "clusters");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(node_count(loaded) == 15, "the 15-node build must round-trip", "clusters");
}

// -----------------------------------------------------------------------------------
// (5) arity_cap_twenty: 20 identical leaves — the arity-cap bisection keeps every
// internal node <= 7 children across the levels.
// -----------------------------------------------------------------------------------
void run_arity_cap_twenty() {
    const TempDb db;
    {
        store::SqliteTreeStore store(db.path);
        FakeEmbedder emb(2);
        std::vector<maintain::LeafInput> leaves;
        for (int i = 0; i < 20; ++i) {
            const std::string t = "L" + std::to_string(i);
            emb.overrides[t] = {1.0F, 0.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        emb.overrides["ok"] = {1.0F, 0.0F};  // every draft: the in-budget default
        FakeLLM llm({"ok"});

        maintain::BuildOptions opts;
        opts.resolution = 1.0F;
        opts.min_comm_size = 4;
        opts.k_neighbors = 32;
        opts.arity_cap = 7;

        const maintain::BuildResult res = maintain::build_tree(leaves, emb, llm, store, opts);

        const std::size_t total = node_count(res.tree);
        std::size_t internal = 0;
        std::size_t max_children = 0;
        for (std::size_t i = 0; i < total; ++i) {
            const core::Node& node = res.tree.node(static_cast<core::NodeId>(i));
            if (!node.is_leaf) {
                ++internal;
                max_children = std::max(max_children, node.child_ids.size());
            }
        }
        CHECK(internal >= 1, "20 leaves must produce at least one internal node", "arity");
        CHECK(max_children <= 7, "every internal node must respect the arity cap", "arity");
        CHECK(all_leaves_reachable(res.tree, 20),
              "all 20 leaves must be reachable from the root", "arity");
        CHECK(leaves_covered_exactly_once(res.tree, 20),
              "each input leaf must be covered exactly once", "arity");
        CHECK(no_orphan(res.tree), "no node may be orphaned", "arity");
        CHECK(total == 20 + internal,
              "the arena must hold exactly the 20 leaves plus the internal nodes",
              "arity");
        core::Tree mutable_tree = res.tree;
        CHECK(!throws_logic_error([&] { core::compute_fidelity_loss(mutable_tree, 2); }),
              "the canonical DP must not throw over the built arena", "arity");
        CHECK(llm.call_count() == internal && llm.remaining() == 0,
              "every internal node costs exactly one in-budget draft (no re-prompts)",
              "arity");
    }

    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    std::size_t loaded_internal = 0;
    for (std::size_t i = 0; i < node_count(loaded); ++i) {
        if (!loaded.node(static_cast<core::NodeId>(i)).is_leaf) {
            ++loaded_internal;
        }
    }
    CHECK(node_count(loaded) == 20 + loaded_internal,
          "the persisted tree must hold exactly 20 leaves plus the internal nodes",
          "arity");
}

// -----------------------------------------------------------------------------------
// (6) guards: every contract violation throws before any embedding, LLM call, or
// mutation.
// -----------------------------------------------------------------------------------
void run_guards() {
    // Blank leaf text -> std::invalid_argument.
    {
        FakeEmbedder emb(2);
        FakeLLM llm({});
        NoopTreeStore store;
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::build_tree(
                {maintain::LeafInput{"   \t\n"}}, emb, llm, store,
                maintain::BuildOptions{});
        });
        CHECK(threw, "a blank leaf text must throw std::invalid_argument", "guard");
        CHECK(llm.call_count() == 0, "the blank-text guard must fire before any call",
              "guard");
    }

    // embedder.dim() == 0 -> std::logic_error.
    {
        FakeEmbedder emb(0);
        FakeLLM llm({});
        NoopTreeStore store;
        const bool threw = throws_logic_error([&] {
            (void)maintain::build_tree(
                {maintain::LeafInput{"fact"}}, emb, llm, store,
                maintain::BuildOptions{});
        });
        CHECK(threw, "embedder.dim()==0 must throw std::logic_error", "guard");
        CHECK(llm.call_count() == 0, "the dim guard must fire before any call", "guard");
    }

    // resolution 0 -> std::invalid_argument.
    {
        FakeEmbedder emb(2);
        FakeLLM llm({});
        NoopTreeStore store;
        maintain::BuildOptions opts;
        opts.resolution = 0.0F;
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::build_tree(
                {maintain::LeafInput{"fact"}}, emb, llm, store, opts);
        });
        CHECK(threw, "opts.resolution == 0 must throw std::invalid_argument", "guard");
        CHECK(llm.call_count() == 0, "the resolution guard must fire before any call",
              "guard");
    }

    // k_neighbors 0 -> std::invalid_argument.
    {
        FakeEmbedder emb(2);
        FakeLLM llm({});
        NoopTreeStore store;
        maintain::BuildOptions opts;
        opts.k_neighbors = 0;
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::build_tree(
                {maintain::LeafInput{"fact"}}, emb, llm, store, opts);
        });
        CHECK(threw, "opts.k_neighbors == 0 must throw std::invalid_argument", "guard");
        CHECK(llm.call_count() == 0, "the k_neighbors guard must fire before any call",
              "guard");
    }

    // min_comm_size 0 -> std::invalid_argument.
    {
        FakeEmbedder emb(2);
        FakeLLM llm({});
        NoopTreeStore store;
        maintain::BuildOptions opts;
        opts.min_comm_size = 0;
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::build_tree(
                {maintain::LeafInput{"fact"}}, emb, llm, store, opts);
        });
        CHECK(threw, "opts.min_comm_size == 0 must throw std::invalid_argument", "guard");
        CHECK(llm.call_count() == 0, "the min_comm_size guard must fire before any call",
              "guard");
    }

    // arity_cap 0 -> std::invalid_argument.
    {
        FakeEmbedder emb(2);
        FakeLLM llm({});
        NoopTreeStore store;
        maintain::BuildOptions opts;
        opts.arity_cap = 0;
        const bool threw = throws_invalid_argument([&] {
            (void)maintain::build_tree(
                {maintain::LeafInput{"fact"}}, emb, llm, store, opts);
        });
        CHECK(threw, "opts.arity_cap == 0 must throw std::invalid_argument", "guard");
        CHECK(llm.call_count() == 0, "the arity_cap guard must fire before any call",
              "guard");
    }
}

}  // namespace

int main() {
    run_zero_leaves();
    run_one_leaf();
    run_three_leaves_single_root();
    run_two_clusters_multi_level();
    run_arity_cap_twenty();
    run_guards();

    if (g_failures == 0) {
        std::printf("tree-rag-maintain-build-tree-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-maintain-build-tree-test: %d CHECK(S) FAILED\n",
                 g_failures);
    return EXIT_FAILURE;
}
