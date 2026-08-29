// incremental_rebuild tests (ADR-0023) — G1 patch parity, dirty propagation,
// interval carry-forward, natural_subcluster, faithfulness reuse, and
// save_tree_with_hierarchy round-trip.
//
// Zero-dependency harness: CHECK + g_failures + main returning failure.
// FakeEmbedder (map overrides + FNV fallback), FakeLLM sentinel, TempDb,
// bit-exact helpers, graph_equal.

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/faithfulness.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/hierarchy_state.hpp"
#include "setr/maintain/incremental_rebuild.hpp"
#include "setr/maintain/insert_leaf.hpp"
#include "setr/maintain/leiden.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace core = setr::core;
namespace maintain = setr::maintain;
namespace store = setr::store;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

constexpr double kTol = 1e-4;

core::Embedding make_emb(std::vector<float> values) {
    core::Embedding e;
    e.values = std::move(values);
    return e;
}

class FakeEmbedder : public core::Embedder {
  public:
    explicit FakeEmbedder(std::size_t dim) : dim_(dim) {}
    std::size_t dim() const override { return dim_; }
    std::vector<float> embed(std::string_view text) const override {
        const std::string key(text);
        const auto it = overrides.find(key);
        if (it != overrides.end()) return it->second;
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
    std::map<std::string, std::vector<float>> overrides;

  private:
    std::size_t dim_;
};

constexpr const char *kThrowSentinel = "!!!THROW!!!";

class FakeLLM : public maintain::TargetLLM {
  public:
    explicit FakeLLM(std::vector<std::string> script) : script_(std::move(script)) {}
    maintain::ChatResult complete(const maintain::ChatParams &) const override {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::size_t i = call_count_++;
        if (i < script_.size() && script_[i] == kThrowSentinel)
            throw std::runtime_error("simulated transport failure");
        maintain::ChatResult r;
        r.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return r;
    }
    std::size_t call_count() const { return call_count_.load(); }

  private:
    std::vector<std::string> script_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::mutex mutex_;
};

struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_incremental_test_" +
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

bool graph_equal(const maintain::Graph &a, const maintain::Graph &b) {
    if (a.adj.size() != b.adj.size()) return false;
    for (std::size_t i = 0; i < a.adj.size(); ++i) {
        if (a.adj[i].size() != b.adj[i].size()) return false;
        for (std::size_t j = 0; j < a.adj[i].size(); ++j) {
            if (a.adj[i][j].to != b.adj[i][j].to) return false;
            if (std::bit_cast<std::uint32_t>(a.adj[i][j].weight) !=
                std::bit_cast<std::uint32_t>(b.adj[i][j].weight))
                return false;
        }
    }
    return true;
}

// faith_of_candidate copy from incremental_rebuild.cpp for gating tests
std::optional<int> faith_of_candidate(const core::Embedding &cand, const core::Embedding &cent) {
    if (cand.values.empty()) return std::nullopt;
    if (cand.values.size() != cent.values.size()) return std::nullopt;
    double n2 = 0;
    for (float v : cent.values)
        n2 += static_cast<double>(v) * v;
    if (std::sqrt(n2) < 1e-6) return std::nullopt;
    std::vector<float> fid(cent.values.size());
    for (std::size_t i = 0; i < fid.size(); ++i)
        fid[i] = cent.values[i] - cand.values[i];
    return core::compute_faithfulness(cand, fid);
}

// -----------------------------------------------------------------------------------
// G1 patch parity: 5-node k=2 + 1 new centroid == full knn_graph
// -----------------------------------------------------------------------------------
void run_patch_parity() {
    std::vector<core::Embedding> old_cents;
    old_cents.push_back(make_emb({1.0F, 0.0F}));
    old_cents.push_back(make_emb({0.707F, 0.707F}));
    old_cents.push_back(make_emb({0.0F, 1.0F}));
    old_cents.push_back(make_emb({-0.707F, 0.707F}));
    old_cents.push_back(make_emb({-1.0F, 0.0F}));
    const std::size_t k = 2;
    maintain::Graph old_g = maintain::knn_graph(old_cents, k);

    std::vector<core::Embedding> new_cents = old_cents;
    new_cents.push_back(make_emb({0.5F, 0.5F}));
    std::vector<bool> changed(new_cents.size(), false);
    changed.back() = true;

    maintain::Graph patched = maintain::patch_knn_graph(old_g, old_cents, new_cents, changed, k);
    maintain::Graph full = maintain::knn_graph(new_cents, k);

    CHECK(graph_equal(patched, full), "patched must equal full recompute", "g1-insert");

    // Second variant: one centroid changed, no new vertex
    std::vector<core::Embedding> mutated = old_cents;
    mutated[2] = make_emb({0.2F, 0.9F});
    std::vector<bool> changed2(mutated.size(), false);
    changed2[2] = true;
    maintain::Graph patched2 = maintain::patch_knn_graph(old_g, old_cents, mutated, changed2, k);
    maintain::Graph full2 = maintain::knn_graph(mutated, k);
    CHECK(graph_equal(patched2, full2), "mutated centroid patch must equal full", "g1-mutate");

    // Verify symmetry and sorted dest
    for (auto &lst : full.adj) {
        for (std::size_t i = 1; i < lst.size(); ++i)
            CHECK(lst[i - 1].to < lst[i].to, "adj must be sorted", "g1-sort");
    }
}

// -----------------------------------------------------------------------------------
// G2 dirty propagation always-upward: Level0 dirty -> Level1,2 dirty
// -----------------------------------------------------------------------------------
void run_dirty_propagation() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    // Build a 3-level tree via build_tree (8*5 leaves)
    std::vector<maintain::LeafInput> leaves;
    const std::vector<std::pair<float, float>> pts = {{1.0F, 0.0F}, {0.707F, 0.707F}};
    for (int j = 0; j < 4; ++j) {
        for (int l = 0; l < 2; ++l) {
            std::string t = "g2_" + std::to_string(j) + "_" + std::to_string(l);
            emb.overrides[t] = {pts[j % 2].first, pts[j % 2].second};
            leaves.push_back(maintain::LeafInput{t});
        }
        // distinct cluster for others
        std::string t2 = "g2b_" + std::to_string(j);
        emb.overrides[t2] = {pts[j % 2].first, pts[j % 2].second};
        leaves.push_back(maintain::LeafInput{t2});
    }
    // Need 12 leaves for some depth; simplify to 8 leaves two clusters
    leaves.clear();
    for (int i = 0; i < 4; ++i) {
        std::string a = "a" + std::to_string(i);
        emb.overrides[a] = {1.0F, 0.0F};
        leaves.push_back(maintain::LeafInput{a});
    }
    for (int i = 0; i < 4; ++i) {
        std::string b = "b" + std::to_string(i);
        emb.overrides[b] = {0.0F, 1.0F};
        leaves.push_back(maintain::LeafInput{b});
    }
    emb.overrides["ok"] = {0.5F, 0.5F};
    FakeLLM llm({"ok", "ok", "ok", "ok", "ok", "ok", "ok", "ok", "ok", "ok"});
    maintain::BuildOptions bopts;
    bopts.k_neighbors = 4;
    bopts.resolution = 1.0F;
    bopts.max_concurrency = 1;
    auto built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    core::Tree tree = built.tree;
    auto hs = sql_store.load_hierarchy_state();
    CHECK(!hs.empty(), "hierarchy must be non-empty after build", "g2-hs");
    CHECK(hs.levels.size() >= 1, "at least one level", "g2-levels");
    CHECK(hs.levels[0].community_assignment.size() == 8, "L0 assignment size == leaf count",
          "g2-size");

    // Insert a new leaf under existing cluster via incremental_rebuild
    // Add leaf directly to tree (simulates insert_leaf mutation)
    core::Node nl;
    nl.text = "new_leaf_g2";
    nl.is_leaf = true;
    nl.own_embedding = make_emb({1.0F, 0.0F});
    core::NodeId new_id = tree.add_node(std::move(nl));
    // Attach to root so collect_all_ids (DFS from root) finds it — rebuild uses reachable
    // leaf set, not arena size.
    tree.node(tree.root()).child_ids.push_back(new_id);

    maintain::MaintainOptions mopts;
    mopts.k_neighbors = 4;
    mopts.resolution = 1.0F;
    mopts.faithfulness_threshold = 60;
    auto res = maintain::incremental_rebuild(tree, hs, emb, mopts, 2);
    CHECK(res.levels_rebuilt >= 1, "Level 0 dirty propagates -> at least 1 level rebuilt",
          "g2-dirty");
    CHECK(!res.dirty_levels.empty(), "dirty_levels non-empty when rebuilt", "g2-dirty2");
    CHECK(!res.dirty_levels.empty() && !res.dirty_levels[0].empty(), "dirty includes L0",
          "g2-dirty-l0");
    if (hs.levels.size() > 1) {
        CHECK(res.dirty_levels.size() > 1 && !res.dirty_levels[1].empty(), "dirty includes L1",
              "g2-dirty-l1");
    }
    CHECK(hs.levels[0].community_assignment.size() == 9, "L0 size ==9 after insert", "g2-grew");
    CHECK(hs.levels[0].knn_adjacency.size() == hs.levels[0].community_assignment.size(),
          "knn_adjacency tracks member count", "g2-adj");
}

// -----------------------------------------------------------------------------------
// G3 interval carry-forward: height 3, Ca height 0 appears across levels
// We verify via build_tree multilevel singleton carry (height 0 leaf carried)
// -----------------------------------------------------------------------------------
void run_interval_carry() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    std::vector<maintain::LeafInput> leaves;
    const std::vector<std::pair<float, float>> cluster_points = {
        {1.0F, 0.0F}, {0.707F, 0.707F}, {0.0F, 1.0F}, {-0.707F, 0.707F}};
    for (std::size_t j = 0; j < cluster_points.size(); ++j) {
        for (int l = 0; l < 5; ++l) {
            std::string t = "c" + std::to_string(j) + std::to_string(l);
            emb.overrides[t] = {cluster_points[j].first, cluster_points[j].second};
            leaves.push_back(maintain::LeafInput{t});
        }
    }
    emb.overrides["s1"] = {0.0F, -1.0F};
    leaves.push_back(maintain::LeafInput{"s1"});
    emb.overrides["ok"] = {0.1F, 0.1F};

    // ContentFake: echo first child
    class ContentLLM : public maintain::TargetLLM {
      public:
        maintain::ChatResult complete(const maintain::ChatParams &p) const override {
            maintain::ChatResult r;
            std::string needle = "Child 1: ";
            auto pos = p.messages[1].content.find(needle);
            if (pos == std::string::npos)
                r.content = "ok";
            else {
                auto b = pos + needle.size();
                auto e = p.messages[1].content.find('\n', b);
                r.content = p.messages[1].content.substr(b, e - b);
            }
            return r;
        }
    } llm;

    maintain::BuildOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 32;
    opts.max_concurrency = 1;
    auto res = maintain::build_tree(leaves, emb, llm, sql_store, opts);
    CHECK(res.tree.node(res.root).subtree_depth == 3, "root depth 3 with multilevel carry",
          "g3-depth");
    auto hs = sql_store.load_hierarchy_state();
    CHECK(hs.levels.size() >= 2, "multilevel hierarchy at least 2 levels", "g3-hs");
    // Height 0 singleton s1 should be present at L0 and carried; verify L0 has 21 members
    CHECK(hs.levels[0].community_assignment.size() == 21, "L0 size 21 leaves", "g3-l0");
    // Verify wrapper exists and height bookkeeping
    bool has_wrapper = false;
    for (std::size_t i = 0; i < res.tree.size(); ++i) {
        const auto &n = res.tree.node(static_cast<core::NodeId>(i));
        if (!n.is_leaf && n.child_ids.size() == 1 && res.tree.node(n.child_ids[0]).is_leaf) {
            has_wrapper = true;
            CHECK(n.subtree_depth == 1, "wrapper depth 1", "g3-wrap");
            CHECK(n.text == "s1", "wrapper carries leaf text", "g3-wrap2");
        }
    }
    CHECK(has_wrapper, "multilevel carry must create wrapper", "g3-wrap3");
}

// -----------------------------------------------------------------------------------
// G4 natural subcluster retained: 6-member community where natural_subcluster splits
// -----------------------------------------------------------------------------------
void run_natural_subcluster() {
    // 6 embeddings: 3 at {1,0}, 3 at {0,1} -> no cross edge (cos 0 clamped)
    std::vector<core::Embedding> cents;
    for (int i = 0; i < 3; ++i)
        cents.push_back(make_emb({1.0F, 0.0F}));
    for (int i = 0; i < 3; ++i)
        cents.push_back(make_emb({0.0F, 1.0F}));
    maintain::Graph g = maintain::knn_graph(cents, 5);
    auto part = maintain::leiden_communities(g, 1.0F);
    // Leiden should already split into 2 (no positive cross edge)
    {
        std::size_t distinct = 0;
        std::vector<std::size_t> seen = part;
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        distinct = seen.size();
        CHECK(distinct == 2, "Leiden splits orthogonal clusters into 2", "g4-leiden");
    }
    auto refined = maintain::natural_subcluster(part, cents, 1.0F);
    {
        std::vector<std::size_t> seen = refined;
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        CHECK(seen.size() == 2, "natural_subcluster retains 2-way split", "g4-natural");
    }

    // Also test incremental_rebuild parent count via build_tree with 6 leaves 3+3
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    std::vector<maintain::LeafInput> leaves;
    for (int i = 0; i < 3; ++i) {
        std::string t = "na" + std::to_string(i);
        emb.overrides[t] = {1.0F, 0.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    for (int i = 0; i < 3; ++i) {
        std::string t = "nb" + std::to_string(i);
        emb.overrides[t] = {0.0F, 1.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    emb.overrides["ok"] = {0.5F, 0.5F};
    FakeLLM llm({"ok", "ok", "ok"});
    maintain::BuildOptions bopts;
    bopts.k_neighbors = 5;
    bopts.resolution = 1.0F;
    auto built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    // Two clusters -> two level-1 parents + root
    CHECK(built.tree.size() == 9, "6 leaves + 2 parents + root == 9", "g4-build");
}

// -----------------------------------------------------------------------------------
// G5 faithfulness reuse: S_A 70 vs S_B 55 -> S_A reused; both <60 -> Empty;
// identical children 65 -> direct copy gated
// -----------------------------------------------------------------------------------
void run_faithfulness_reuse() {
    // Direct faithfulness checks
    core::Embedding centroid = make_emb({0.5F, 0.5F});
    // Candidate A at {1,0}: cos 0.707 -> 71
    core::Embedding candA = make_emb({1.0F, 0.0F});
    auto fA = faith_of_candidate(candA, centroid);
    CHECK(fA.has_value() && *fA == 71, "faith A should be 71", "g5-fa");
    // Candidate B rotated further: {0,-1} orthogonal-ish? {0,-1} vs {0.5,0.5}= dot -0.5
    // /1*0.707=-0.707=> -71
    core::Embedding candB = make_emb({0.0F, -1.0F});
    auto fB = faith_of_candidate(candB, centroid);
    CHECK(fB.has_value() && *fB < 60, "faith B below threshold", "g5-fb");
    // Argmax picks A
    CHECK(fA.value() > fB.value(), "A beats B", "g5-argmax");

    // Tie -> lowest NodeId
    // Two candidates with same faith 71 should tie to lowest id
    // faith_of_candidate for two identical embeddings gives same value; incremental_rebuild tie is
    // lowest id.

    // Both <60 -> Empty (gate fails)
    core::Embedding low1 = make_emb({-1.0F, 0.0F});  // cos with {0.5,0.5} ~ -0.707 => -71
    core::Embedding low2 = make_emb({0.0F, -1.0F});
    auto fl1 = faith_of_candidate(low1, centroid);
    auto fl2 = faith_of_candidate(low2, centroid);
    CHECK(fl1.has_value() && *fl1 < 60 && fl2.has_value() && *fl2 < 60, "both below 60 -> Empty",
          "g5-empty");

    // Identical children case: children both at {1,0} -> centroid {1,0} -> leaf faith 100
    core::Embedding child = make_emb({1.0F, 0.0F});
    core::Embedding cent_same = make_emb({1.0F, 0.0F});
    auto f_same = faith_of_candidate(child, cent_same);
    CHECK(f_same.has_value() && *f_same == 100, "identical children faith 100", "g5-ident");

    // Now test incremental_rebuild reuse counts coherence
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    std::vector<maintain::LeafInput> leaves;
    for (int i = 0; i < 4; ++i) {
        std::string t = "ra" + std::to_string(i);
        emb.overrides[t] = {1.0F, 0.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    for (int i = 0; i < 4; ++i) {
        std::string t = "rb" + std::to_string(i);
        emb.overrides[t] = {0.0F, 1.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    emb.overrides["ok"] = {0.5F, 0.5F};
    FakeLLM llm({"ok", "ok", "ok", "ok", "ok"});
    maintain::BuildOptions bopts;
    bopts.k_neighbors = 32;
    bopts.resolution = 1.0F;
    auto built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    core::Tree tree = built.tree;
    auto hs = sql_store.load_hierarchy_state();
    // Mutate one leaf to trigger rebuild and keep old parents as reuse candidates
    core::Node extra;
    extra.text = "extra";
    extra.is_leaf = true;
    extra.own_embedding = make_emb({1.0F, 0.0F});
    core::NodeId extra_id = tree.add_node(std::move(extra));
    tree.node(tree.root()).child_ids.push_back(extra_id);
    maintain::MaintainOptions mopts;
    mopts.k_neighbors = 32;
    mopts.resolution = 1.0F;
    mopts.faithfulness_threshold = 60;
    auto res = maintain::incremental_rebuild(tree, hs, emb, mopts, 2);
    CHECK(res.parents_created + res.wrappers_created + 9 <= tree.size(),
          "parents+wrappers coherent with tree size", "g5-coherent");
    CHECK(res.reused_nodes + res.empty_nodes <= res.parents_created,
          "reused+empty <= parents_created", "g5-counts");
    // At threshold 60, some parents likely Empty or reused depending on faith; ensure counts
    // non-negative
    CHECK(res.empty_nodes + res.reused_nodes <= res.parents_created + res.wrappers_created,
          "empty+reused bounded", "g5-bounded");
    CHECK(res.reused_nodes >= 1 || res.empty_nodes >= 1,
          "faithfulness gate produced reuse or empty", "g5-reuse");
    // TODO: verify lowest NodeId tie-break by inspecting reused node identity — see
    // faithfulness spec ADR-0023 §faithfulness-gate (argmax tie lowest id).
}

// -----------------------------------------------------------------------------------
// G6 save_tree_with_hierarchy round-trip via TempDb
// -----------------------------------------------------------------------------------
void run_hierarchy_roundtrip() {
    const TempDb db;
    {
        store::SqliteTreeStore sql_store(db.path);
        core::Tree t;
        core::Node r;
        r.text = "root";
        r.is_leaf = false;
        r.own_embedding = make_emb({0.1F, 0.2F});
        r.fidelity = {0.0F, 0.0F};
        r.subtree_depth = 1;
        t.add_node(std::move(r));
        for (int i = 0; i < 4; ++i) {
            core::Node leaf;
            leaf.text = "leaf" + std::to_string(i);
            leaf.is_leaf = true;
            leaf.own_embedding = make_emb({float(i), float(i) * 0.5F});
            leaf.subtree_depth = 0;
            t.add_node(std::move(leaf));
            t.node(0).child_ids.push_back(static_cast<core::NodeId>(i + 1));
        }
        t.set_root(0);

        maintain::HierarchyState hs;
        maintain::PerLevelHierarchyState l0;
        l0.community_assignment = {0, 0, 1, 1};
        l0.knn_adjacency = {{{1, 0.9F}}, {{0, 0.9F}}, {{3, 0.8F}}, {{2, 0.8F}}};
        l0.height = 0;
        maintain::PerLevelHierarchyState l1;
        l1.community_assignment = {0, 0};
        l1.knn_adjacency = {{{1, 0.5F}}, {{0, 0.5F}}};
        l1.height = 1;
        hs.levels.push_back(std::move(l0));
        hs.levels.push_back(std::move(l1));

        sql_store.save_tree_with_hierarchy(t, hs);

        auto loaded_hs = sql_store.load_hierarchy_state();
        CHECK(loaded_hs.levels.size() == 2, "roundtrip levels size 2", "g6-size");
        CHECK(loaded_hs.levels[0].community_assignment == hs.levels[0].community_assignment,
              "community_assignment bit-exact", "g6-comm");
        CHECK(loaded_hs.levels[0].knn_adjacency.size() == hs.levels[0].knn_adjacency.size(),
              "adj size", "g6-adj");
        for (std::size_t i = 0; i < hs.levels[0].knn_adjacency.size(); ++i) {
            CHECK(loaded_hs.levels[0].knn_adjacency[i].size() ==
                      hs.levels[0].knn_adjacency[i].size(),
                  "adj inner size", "g6-adj2");
            for (std::size_t j = 0; j < hs.levels[0].knn_adjacency[i].size(); ++j) {
                CHECK(loaded_hs.levels[0].knn_adjacency[i][j].first ==
                          hs.levels[0].knn_adjacency[i][j].first,
                      "adj to exact", "g6-to");
                CHECK(
                    std::bit_cast<std::uint32_t>(loaded_hs.levels[0].knn_adjacency[i][j].second) ==
                        std::bit_cast<std::uint32_t>(hs.levels[0].knn_adjacency[i][j].second),
                    "weight bit-exact", "g6-weight");
            }
        }
        CHECK(loaded_hs.levels[0].height == hs.levels[0].height, "height exact", "g6-height");

        // Reopen and verify
        store::SqliteTreeStore reader(db.path);
        auto hs2 = reader.load_hierarchy_state();
        CHECK(hs2.levels.size() == 2, "reopen levels 2", "g6-reopen");
        auto tree2 = reader.load_tree();
        CHECK(tree2.size() == t.size(), "tree roundtrip size", "g6-tree");
    }
    // Legacy DB with tree but no hierarchy rows -> empty without throw
    {
        const TempDb db2;
        store::SqliteTreeStore writer(db2.path);
        core::Tree t;
        core::Node n;
        n.text = "sole";
        n.is_leaf = true;
        n.own_embedding = make_emb({1.0F, 2.0F});
        t.add_node(std::move(n));
        t.set_root(0);
        writer.save_tree(t);  // no hierarchy
        store::SqliteTreeStore reader(db2.path);
        bool threw = false;
        maintain::HierarchyState hs;
        try {
            hs = reader.load_hierarchy_state();
        } catch (...) {
            threw = true;
        }
        CHECK(!threw, "legacy DB must not throw", "g6-legacy");
        CHECK(hs.empty(), "legacy DB hierarchy empty", "g6-legacy2");
        // Empty save/load
        maintain::HierarchyState empty;
        writer.save_hierarchy_state(empty);
        auto hs3 = writer.load_hierarchy_state();
        CHECK(hs3.empty(), "empty hierarchy roundtrip empty", "g6-empty");
    }
}

// -----------------------------------------------------------------------------------
// G7 multi-dirty patch bit-identity: patch_knn_graph must equal knn_graph for
// several dirty sets at n = 50, 120, k = 8 (deterministic random normalized
// embeddings). .to lists identical, weights within 1e-5.
// -----------------------------------------------------------------------------------
bool graphs_match_within_tol(const maintain::Graph &a, const maintain::Graph &b) {
    if (a.adj.size() != b.adj.size()) return false;
    for (std::size_t i = 0; i < a.adj.size(); ++i) {
        if (a.adj[i].size() != b.adj[i].size()) return false;
        for (std::size_t j = 0; j < a.adj[i].size(); ++j) {
            if (a.adj[i][j].to != b.adj[i][j].to) return false;
            if (std::fabs(a.adj[i][j].weight - b.adj[i][j].weight) > 1e-5F) return false;
        }
    }
    return true;
}

void run_multi_dirty_patch_identity() {
    constexpr std::size_t kDim = 384;
    constexpr std::size_t k = 8;
    for (const std::size_t n : {std::size_t{50}, std::size_t{120}}) {
        // Deterministic random L2-normalized embeddings (fixed mt19937 seed).
        std::mt19937 rng(static_cast<std::uint32_t>(12345 + n));
        std::normal_distribution<double> dist(0.0, 1.0);
        std::vector<core::Embedding> full(n);
        for (auto &e : full) {
            e.values.resize(kDim);
            double sum = 0.0;
            for (float &v : e.values) {
                const double x = dist(rng);
                v = static_cast<float>(x);
                sum += x * x;
            }
            const double norm = std::sqrt(sum);
            for (float &v : e.values)
                v = static_cast<float>(v / norm);
        }
        // (a) suffix append: dirty = {n-3, n-2, n-1} (the last three are new).
        {
            std::vector<core::Embedding> old_cents(full.begin(), full.end() - 3);
            std::vector<bool> dirty(n, false);
            for (std::size_t i = n - 3; i < n; ++i)
                dirty[i] = true;
            const maintain::Graph old_g = maintain::knn_graph(old_cents, k);
            const maintain::Graph patched =
                maintain::patch_knn_graph(old_g, old_cents, full, dirty, k);
            const maintain::Graph full_g = maintain::knn_graph(full, k);
            CHECK(graphs_match_within_tol(patched, full_g),
                  "suffix dirty set patch must equal full knn_graph", "g7-multi-suffix");
        }
        // (b) spread: dirty = {1, n/2, n-1} — two CHANGED vertices plus one new
        // vertex at the end.
        {
            std::vector<core::Embedding> old_cents(full.begin(), full.end() - 1);
            auto perturb = [](core::Embedding e) {
                std::reverse(e.values.begin(), e.values.end());
                double sum = 0.0;
                for (float v : e.values)
                    sum += static_cast<double>(v) * v;
                const double norm = std::sqrt(sum);
                for (float &v : e.values)
                    v = static_cast<float>(v / norm);
                return e;
            };
            old_cents[1] = perturb(old_cents[1]);
            old_cents[n / 2] = perturb(old_cents[n / 2]);
            std::vector<bool> dirty(n, false);
            dirty[1] = true;
            dirty[n / 2] = true;
            dirty[n - 1] = true;
            const maintain::Graph old_g = maintain::knn_graph(old_cents, k);
            const maintain::Graph patched =
                maintain::patch_knn_graph(old_g, old_cents, full, dirty, k);
            const maintain::Graph full_g = maintain::knn_graph(full, k);
            CHECK(graphs_match_within_tol(patched, full_g),
                  "spread dirty set patch must equal full knn_graph", "g7-multi-spread");
        }
    }
}

// -----------------------------------------------------------------------------------
// G8 patch-through-rebuild equivalence: inserting leaves through the incremental
// path (insert_leaf -> full rebuild -> 3 more inserts -> seeded rebuild) must
// produce the same reachable structure (per-node text + child_ids, canonicalized
// by text since arena ids differ) as a fresh tree with all leaves inserted and a
// single full rebuild.
//
// K = 100 (deviation from the 25-40 suggestion, see below): the ADR-0023 D4 seed
// gate only fires when new_leaves <= max(1, leaves/32); with 3 inserts that needs
// leaves.size() >= 96, so K = 100 makes the second rebuild genuinely seeded.
// Leaf "p0" is placed on the unit x-axis and every other leaf in the orthogonal
// 7-dim subspace, so the reuse gate's candidates (root 0 emb = p0's embedding,
// and later the first rebuild's parents, all of whose centroids stay in the
// subspace) have cosine 0 vs every parent centroid — nothing is ever reused and
// every internal text is "" in both arms, making the text-canonicalized
// comparison exact.
// -----------------------------------------------------------------------------------
core::Embedding unit_axis_emb(std::size_t dim, std::size_t axis) {
    core::Embedding e;
    e.values.assign(dim, 0.0F);
    e.values[axis] = 1.0F;
    return e;
}

// Deterministic unit vector in the 7-dim subspace orthogonal to axis 0.
core::Embedding subspace_emb(std::uint64_t seed, std::size_t dim) {
    core::Embedding e;
    e.values.assign(dim, 0.0F);
    std::uint64_t h = 1469598103934665603ULL ^ seed;
    double sum = 0.0;
    for (std::size_t d = 1; d < dim; ++d) {
        h = h * 1099511628211ULL;
        h ^= (h >> 33);
        const std::uint64_t lane = (h >> 33) % 2000;
        const float v = static_cast<float>(static_cast<int>(lane) - 1000) / 1000.0F;
        e.values[d] = v;
        sum += static_cast<double>(v) * v;
    }
    const double norm = std::sqrt(sum);
    if (norm > 0.0) {
        for (std::size_t d = 1; d < dim; ++d) {
            e.values[d] = static_cast<float>(e.values[d] / norm);
        }
    }
    return e;
}

std::string canonical_text_tree(const core::Tree &tree) {
    std::function<std::string(core::NodeId)> visit = [&](core::NodeId id) -> std::string {
        const core::Node &n = tree.node(id);
        if (n.is_leaf) {
            return "L:" + n.text;
        }
        std::vector<std::string> kids;
        for (const core::NodeId c : n.child_ids) {
            kids.push_back(visit(c));
        }
        std::sort(kids.begin(), kids.end());
        std::string s = "I:" + n.text + ":{";
        for (const std::string &kid : kids) {
            s += kid + ",";
        }
        s += "}";
        return s;
    };
    return visit(tree.root());
}

void run_patch_through_rebuild_equivalence() {
    constexpr std::size_t kDim = 8;
    constexpr std::size_t kBase = 100;  // >= 96 so the 3% seed gate fires with 3 inserts
    constexpr std::size_t kExtra = 3;
    constexpr std::size_t kK = 8;

    const auto add_override = [](FakeEmbedder &emb, const std::string &t, std::size_t index) {
        emb.overrides[t] = (index == 0)
                               ? unit_axis_emb(kDim, 0).values
                               : subspace_emb(static_cast<std::uint64_t>(index), kDim).values;
    };

    // (i) incremental arm: insert K (full rebuild) -> insert 3 (seeded rebuild).
    std::string inc_canon;
    {
        const TempDb db;
        store::SqliteTreeStore sql_store(db.path);
        FakeEmbedder emb(kDim);
        core::Tree tree;
        core::HierarchyState hs;
        maintain::MaintainOptions mopts;
        mopts.k_neighbors = kK;
        mopts.resolution = 1.0F;
        mopts.faithfulness_threshold = 60;
        for (std::size_t i = 0; i < kBase; ++i) {
            const std::string t = (i == 0) ? "p0" : "p" + std::to_string(i);
            add_override(emb, t, i);
            (void)maintain::insert_leaf(tree, emb, sql_store, t, maintain::InsertOptions{});
        }
        const maintain::IncrementalRebuildResult r1 =
            maintain::incremental_rebuild(tree, hs, emb, mopts, kDim);
        CHECK(r1.levels_rebuilt >= 1, "first rebuild (empty hierarchy -> full) runs", "g8-r1");
        core::compute_fidelity_loss(tree, kDim);
        core::compute_subtree_depths(tree);
        CHECK(hs.levels[0].knn_adjacency.size() == kBase, "hierarchy level-0 covers the K leaves",
              "g8-hs0");
        for (std::size_t i = 0; i < kExtra; ++i) {
            const std::string t = "x" + std::to_string(i);
            add_override(emb, t, kBase + i);
            (void)maintain::insert_leaf(tree, emb, sql_store, t, maintain::InsertOptions{});
        }
        // Seed gate: old_count = kBase, new_leaves = 3 <= max(1, 103/32 = 3).
        const maintain::IncrementalRebuildResult r2 =
            maintain::incremental_rebuild(tree, hs, emb, mopts, kDim);
        CHECK(r2.levels_rebuilt >= 1, "second rebuild runs (seeded path)", "g8-r2");
        CHECK(hs.levels[0].knn_adjacency.size() == kBase + kExtra,
              "hierarchy level-0 covers all leaves after the seeded rebuild", "g8-hs1");
        core::compute_fidelity_loss(tree, kDim);
        core::compute_subtree_depths(tree);
        inc_canon = canonical_text_tree(tree);
    }

    // (ii) control arm: same leaf sequence, single full rebuild from an empty
    // hierarchy (no seed).
    {
        const TempDb db2;
        store::SqliteTreeStore sql_store2(db2.path);
        FakeEmbedder emb2(kDim);
        core::Tree tree2;
        core::HierarchyState hs2;
        maintain::MaintainOptions mopts2;
        mopts2.k_neighbors = kK;
        mopts2.resolution = 1.0F;
        mopts2.faithfulness_threshold = 60;
        for (std::size_t i = 0; i < kBase + kExtra; ++i) {
            const std::string t = (i < kBase) ? ((i == 0) ? "p0" : "p" + std::to_string(i))
                                              : "x" + std::to_string(i - kBase);
            add_override(emb2, t, i);
            (void)maintain::insert_leaf(tree2, emb2, sql_store2, t, maintain::InsertOptions{});
        }
        const maintain::IncrementalRebuildResult rc =
            maintain::incremental_rebuild(tree2, hs2, emb2, mopts2, kDim);
        CHECK(rc.levels_rebuilt >= 1, "control single rebuild runs", "g8-ctrl");
        core::compute_fidelity_loss(tree2, kDim);
        core::compute_subtree_depths(tree2);
        CHECK(canonical_text_tree(tree2) == inc_canon,
              "seeded incremental rebuild == full rebuild (identical reachable structure)",
              "g8-struct");
    }
}

// -----------------------------------------------------------------------------------
// G9 clean skip (ADR-0023 Decision 2): a second incremental_rebuild with an
// unchanged tree + hierarchy must return immediately (levels_rebuilt == 0, empty
// dirty_levels) WITHOUT mutating the tree or the hierarchy.
// -----------------------------------------------------------------------------------
std::string snapshot_tree(const core::Tree &tree) {
    std::vector<core::NodeId> ids = core::collect_all_ids(tree);
    std::sort(ids.begin(), ids.end());
    std::string out;
    for (const core::NodeId id : ids) {
        const core::Node &n = tree.node(id);
        out += std::to_string(id) + ":" + (n.is_leaf ? "L" : "I") + ":" + n.text + ":[";
        for (const core::NodeId c : n.child_ids) {
            out += std::to_string(c) + ",";
        }
        out += "];";
    }
    return out;
}

void run_clean_skip() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    std::vector<maintain::LeafInput> leaves;
    for (int i = 0; i < 4; ++i) {
        const std::string t = "sk" + std::to_string(i);
        emb.overrides[t] = {1.0F, 0.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    for (int i = 0; i < 4; ++i) {
        const std::string t = "skB" + std::to_string(i);
        emb.overrides[t] = {0.0F, 1.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    emb.overrides["ok"] = {0.5F, 0.5F};
    FakeLLM llm({"ok", "ok", "ok"});
    maintain::BuildOptions bopts;
    bopts.k_neighbors = 32;
    bopts.resolution = 1.0F;
    auto built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    core::Tree tree = built.tree;
    maintain::HierarchyState hs = sql_store.load_hierarchy_state();
    CHECK(hs.levels[0].knn_adjacency.size() == 8, "built hierarchy level-0 has 8 members",
          "g9-hs0");
    const std::string before = snapshot_tree(tree);
    maintain::MaintainOptions mopts;
    mopts.k_neighbors = 32;
    mopts.resolution = 1.0F;
    const maintain::IncrementalRebuildResult res =
        maintain::incremental_rebuild(tree, hs, emb, mopts, 2);
    CHECK(res.levels_rebuilt == 0, "clean tree + unchanged hierarchy -> no rebuild", "g9-skip");
    CHECK(res.dirty_levels.empty(), "clean skip leaves dirty_levels empty", "g9-skip2");
    CHECK(snapshot_tree(tree) == before, "clean skip must not mutate the tree", "g9-skip3");
    CHECK(hs.levels[0].knn_adjacency.size() == 8, "clean skip must not touch the hierarchy",
          "g9-skip4");
}

void run_error_contracts() {
    core::Tree t;
    core::Node n;
    n.text = "x";
    n.is_leaf = true;
    n.own_embedding = make_emb({1.0F, 0.0F});
    t.add_node(std::move(n));
    t.set_root(0);
    maintain::HierarchyState hs;
    FakeEmbedder emb(2);
    maintain::MaintainOptions opts;
    bool threw = false;
    try {
        (void)maintain::incremental_rebuild(t, hs, emb, opts, 0);
    } catch (const std::logic_error &) {
        threw = true;
    }
    CHECK(threw, "d_emb 0 must throw logic_error", "err-demb");
    threw = false;
    opts.resolution = 0.0F;
    try {
        (void)maintain::incremental_rebuild(t, hs, FakeEmbedder(2), opts, 2);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw, "resolution 0 must throw invalid_argument", "err-res");
}

}  // namespace

int main() {
    run_patch_parity();
    run_dirty_propagation();
    run_interval_carry();
    run_natural_subcluster();
    run_faithfulness_reuse();
    run_hierarchy_roundtrip();
    run_multi_dirty_patch_identity();
    run_patch_through_rebuild_equivalence();
    run_clean_skip();
    run_error_contracts();

    if (g_failures == 0) {
        std::printf("setr-maintain-incremental-rebuild-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-incremental-rebuild-test: %d CHECK(S) FAILED\n",
                 g_failures);
    return EXIT_FAILURE;
}
