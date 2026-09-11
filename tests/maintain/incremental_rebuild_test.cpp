// incremental_rebuild tests (ADR-0023) — G1 patch parity (generalized
// add/remove/replace), dirty propagation with parent preservation, interval
// carry-forward via per-level member_ids, natural_subcluster unchanged-community
// reuse, faithfulness reuse, oracle round-trip, patch-through-rebuild
// equivalence, clean skip, error contracts, preservation after a single insert,
// and incremental determinism.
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

#include "detail/cluster_util.hpp"
#include "harness.hpp"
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

    // (1) add one vertex: identity-prefix mapping, last vertex new (npos)
    std::vector<core::Embedding> new_cents = old_cents;
    new_cents.push_back(make_emb({0.5F, 0.5F}));
    std::vector<std::size_t> old_pos(new_cents.size(), std::numeric_limits<std::size_t>::max());
    for (std::size_t i = 0; i < old_cents.size(); ++i)
        old_pos[i] = i;

    maintain::Graph patched = maintain::patch_knn_graph(old_g, old_cents, new_cents, old_pos, k);
    maintain::Graph full = maintain::knn_graph(new_cents, k);
    CHECK(graph_equal(patched, full), "add-vertex patch must equal full recompute", "g1-add");

    // (2) one centroid changed, no new vertex: identity mapping, dirty via
    // old-centroid != new-centroid (exact float)
    std::vector<core::Embedding> mutated = old_cents;
    mutated[2] = make_emb({0.2F, 0.9F});
    std::vector<std::size_t> old_pos2(mutated.size());
    for (std::size_t i = 0; i < mutated.size(); ++i)
        old_pos2[i] = i;
    maintain::Graph patched2 = maintain::patch_knn_graph(old_g, old_cents, mutated, old_pos2, k);
    maintain::Graph full2 = maintain::knn_graph(mutated, k);
    CHECK(graph_equal(patched2, full2), "mutated centroid patch must equal full", "g1-mutate");

    // (3) remove one vertex: the old member is absent from the new list
    std::vector<core::Embedding> removed = {old_cents[0], old_cents[1], old_cents[3], old_cents[4]};
    std::vector<std::size_t> old_pos3 = {0, 1, 3, 4};
    maintain::Graph patched3 = maintain::patch_knn_graph(old_g, old_cents, removed, old_pos3, k);
    maintain::Graph full3 = maintain::knn_graph(removed, k);
    CHECK(graph_equal(patched3, full3), "removal patch must equal full recompute", "g1-remove");

    // (4) unchanged input: identity mapping, no dirty (carry path only)
    std::vector<std::size_t> old_pos4(old_cents.size());
    for (std::size_t i = 0; i < old_cents.size(); ++i)
        old_pos4[i] = i;
    maintain::Graph patched4 = maintain::patch_knn_graph(old_g, old_cents, old_cents, old_pos4, k);
    maintain::Graph full4 = maintain::knn_graph(old_cents, k);
    CHECK(graph_equal(patched4, full4), "unchanged patch must equal full recompute",
          "g1-unchanged");

    // (4b) a short/absent old adjacency cannot be patched: a clean vertex whose old
    // row is missing would silently contribute NO edges, so the guard must fall
    // back to the full recompute (same as the old_pos_of_new size guard).
    {
        maintain::Graph short_graph = old_g;
        short_graph.adj.pop_back();  // 4 rows for 5 old centroids
        const maintain::Graph patched_short =
            maintain::patch_knn_graph(short_graph, old_cents, new_cents, old_pos, k);
        CHECK(graph_equal(patched_short, full),
              "a short old adjacency must fall back to the full recompute", "g1-short-adj");

        const maintain::Graph empty_graph;
        const maintain::Graph patched_empty =
            maintain::patch_knn_graph(empty_graph, old_cents, new_cents, old_pos, k);
        CHECK(graph_equal(patched_empty, full),
              "an absent old adjacency must fall back to the full recompute", "g1-empty-adj");
    }

    // (5) deterministic random cases: additions + removals + replacements +
    // unchanged members mixed together (fixed seed)
    constexpr std::size_t kDim = 8;
    std::mt19937 rng(20260829u);
    std::normal_distribution<double> dist(0.0, 1.0);
    auto random_emb = [&](std::size_t dim) {
        core::Embedding e;
        e.values.resize(dim);
        double sum = 0.0;
        for (float &v : e.values) {
            const double x = dist(rng);
            v = static_cast<float>(x);
            sum += x * x;
        }
        const double norm = std::sqrt(sum);
        if (norm > 0.0) {
            for (float &v : e.values)
                v = static_cast<float>(v / norm);
        }
        return e;
    };
    for (std::size_t trial = 0; trial < 40; ++trial) {
        const std::size_t m = 8 + (rng() % 20);
        std::vector<core::Embedding> oc;
        for (std::size_t i = 0; i < m; ++i)
            oc.push_back(random_emb(kDim));
        const maintain::Graph og = maintain::knn_graph(oc, k);
        std::vector<core::Embedding> nc;
        std::vector<std::size_t> op;
        for (std::size_t i = 0; i < m; ++i) {
            if (rng() % 3 == 0) continue;  // removed
            core::Embedding e = oc[i];
            if (rng() % 4 == 0) e = random_emb(kDim);  // replaced
            nc.push_back(std::move(e));
            op.push_back(i);
        }
        const std::size_t adds = rng() % 4;
        for (std::size_t a = 0; a < adds; ++a) {
            nc.push_back(random_emb(kDim));
            op.push_back(std::numeric_limits<std::size_t>::max());
        }
        const maintain::Graph patched_r = maintain::patch_knn_graph(og, oc, nc, op, k);
        const maintain::Graph full_r = maintain::knn_graph(nc, k);
        CHECK(graph_equal(patched_r, full_r), "random add/remove/replace patch == full",
              "g1-random");
    }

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
    std::vector<maintain::LeafInput> leaves;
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
    FakeLLM llm({"ok", "ok", "ok"});
    maintain::BuildOptions bopts;
    bopts.k_neighbors = 4;
    bopts.resolution = 1.0F;
    bopts.max_concurrency = 1;
    auto built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    core::Tree tree = built.tree;
    // The arena build_tree just persisted: its ids ARE the stored ids.
    auto hs = sql_store.load_hierarchy_state(tree, store::OracleIdSpace::SavedArena);
    CHECK(!hs.empty(), "hierarchy must be non-empty after build", "g2-hs");
    CHECK(hs.levels.size() >= 1, "at least one level", "g2-levels");
    CHECK(hs.levels[0].community_assignment.size() == 8, "L0 assignment size == leaf count",
          "g2-size");
    CHECK(hs.levels[0].member_ids.size() == 8, "L0 member_ids == leaf count", "g2-mids");

    // The b-cluster parent at level 1: the parent whose children are the b
    // leaves. With preservation it must keep its arena id, text and child_ids.
    core::NodeId p_b = std::numeric_limits<core::NodeId>::max();
    for (const core::NodeId id : hs.levels[1].member_ids) {
        const core::Node &n = tree.node(id);
        if (!n.is_leaf && n.child_ids.size() == 4 &&
            tree.node(n.child_ids.front()).text.rfind("b", 0) == 0) {
            p_b = id;
        }
    }
    CHECK(p_b != std::numeric_limits<core::NodeId>::max(), "found the b-cluster parent", "g2-pb");
    const std::string p_b_text = tree.node(p_b).text;
    const std::vector<core::NodeId> p_b_children = tree.node(p_b).child_ids;

    // Insert a new leaf under the a-cluster (reachable via the root).
    core::Node nl;
    nl.text = "new_leaf_g2";
    nl.is_leaf = true;
    nl.own_embedding = make_emb({1.0F, 0.0F});
    core::NodeId new_id = tree.add_node(std::move(nl));
    tree.node(tree.root()).child_ids.push_back(new_id);
    const std::size_t size_before = tree.size();

    maintain::MaintainOptions mopts;
    mopts.k_neighbors = 4;
    mopts.resolution = 1.0F;
    mopts.faithfulness_threshold = 60;
    auto res = maintain::incremental_rebuild(tree, hs, emb, mopts, 2);
    // Always-upward cascade: level 0 dirty -> every level down to the root is
    // reclustered (levels_rebuilt == hierarchy level count - 1, excluding the
    // recorded root level).
    CHECK(res.levels_rebuilt == hs.levels.size() - 1, "Level 0 dirty propagates to every level",
          "g2-dirty");
    CHECK(res.dirty_levels.size() == res.levels_rebuilt,
          "dirty_levels has one member list per reclustered level", "g2-dirty2");
    CHECK(!res.dirty_levels.empty() && !res.dirty_levels[0].empty(), "dirty includes L0",
          "g2-dirty-l0");
    if (res.dirty_levels.size() > 1) {
        CHECK(!res.dirty_levels[1].empty(), "dirty includes L1", "g2-dirty-l1");
    }
    CHECK(hs.levels[0].community_assignment.size() == 9, "L0 size ==9 after insert", "g2-grew");
    CHECK(hs.levels[0].knn_adjacency.size() == hs.levels[0].community_assignment.size(),
          "knn_adjacency tracks member count", "g2-adj");
    CHECK(hs.levels[0].member_ids.size() == 9, "L0 member_ids == 9", "g2-mids2");

    // Preservation: the untouched b-cluster parent keeps its arena id, text and
    // child_ids; only the affected a-cluster produces a new parent (plus the
    // new root from the degenerate guard).
    CHECK(std::find(hs.levels[1].member_ids.begin(), hs.levels[1].member_ids.end(), p_b) !=
              hs.levels[1].member_ids.end(),
          "unchanged community's parent preserved (same arena id)", "g2-pres-id");
    CHECK(tree.node(p_b).text == p_b_text, "preserved parent text unchanged", "g2-pres-text");
    CHECK(tree.node(p_b).child_ids == p_b_children, "preserved parent children unchanged",
          "g2-pres-children");
    CHECK(res.parents_created + res.wrappers_created <= 2,
          "single insert: at most 2 new parents across all levels", "g2-new-parents");
    CHECK(tree.size() == size_before + 2, "one new level-0 parent + one new root", "g2-growth");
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
    auto hs = sql_store.load_hierarchy_state(res.tree, store::OracleIdSpace::SavedArena);
    CHECK(hs.levels.size() >= 2, "multilevel hierarchy at least 2 levels", "g3-hs");
    // Height 0 singleton s1 should be present at L0 and carried; verify L0 has 21 members
    CHECK(hs.levels[0].community_assignment.size() == 21, "L0 size 21 leaves", "g3-l0");
    CHECK(hs.levels[0].member_ids.size() == 21, "L0 member_ids == 21 leaves", "g3-l0m");
    // Interval carry-forward: the carried singleton s1 appears in the member_ids
    // of consecutive levels (0..last real level) and is ABSENT from the final
    // root level's member_ids (= {root}) — it joined the degenerate root's
    // plural community there (wrapped, so it is no longer a level member).
    core::NodeId s1_id = std::numeric_limits<core::NodeId>::max();
    for (const core::NodeId id : hs.levels[0].member_ids) {
        if (res.tree.node(id).text == "s1") s1_id = id;
    }
    CHECK(s1_id != std::numeric_limits<core::NodeId>::max(), "found s1 in level-0 member_ids",
          "g3-s1id");
    std::size_t carry_levels = 0;
    for (std::size_t lvl = 0; lvl < hs.levels.size(); ++lvl) {
        const auto &mids = hs.levels[lvl].member_ids;
        const bool present = std::find(mids.begin(), mids.end(), s1_id) != mids.end();
        if (lvl + 1 < hs.levels.size()) {
            CHECK(present, "carried singleton present in consecutive level member_ids", "g3-carry");
            if (present) ++carry_levels;
        } else {
            CHECK(!present, "carried singleton absent from the root level member_ids",
                  "g3-carry-root");
        }
    }
    CHECK(carry_levels >= 2, "carried through at least two consecutive levels", "g3-carry2");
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

    // natural_subcluster_community: the public per-community helper runs the
    // EXACT internal recursion on an index subset — flat for a coherent
    // community, split for a mixed one.
    {
        std::vector<core::Embedding> comm_cents;
        for (int i = 0; i < 3; ++i)
            comm_cents.push_back(make_emb({1.0F, 0.0F}));
        for (int i = 0; i < 3; ++i)
            comm_cents.push_back(make_emb({0.0F, 1.0F}));
        auto flat = maintain::natural_subcluster_community({0, 1, 2}, comm_cents, 1.0F);
        CHECK(flat.size() == 1 && flat[0] == (std::vector<std::size_t>{0, 1, 2}),
              "per-community helper keeps a coherent community flat", "g4-community");
        auto split = maintain::natural_subcluster_community({0, 1, 2, 3, 4, 5}, comm_cents, 1.0F);
        CHECK(split.size() == 2 && split[0] == (std::vector<std::size_t>{0, 1, 2}) &&
                  split[1] == (std::vector<std::size_t>{3, 4, 5}),
              "per-community helper splits an orthogonal pair", "g4-community2");
    }

    // Unchanged-community reuse through incremental_rebuild: insert one leaf
    // into the a-cluster; the untouched b-cluster members keep their EXACT old
    // final-partition values (identical assignment on the untouched community)
    // and their parent arena node.
    {
        const TempDb db2;
        store::SqliteTreeStore sql_store2(db2.path);
        FakeEmbedder emb2(2);
        std::vector<maintain::LeafInput> leaves2;
        for (int i = 0; i < 6; ++i) {
            std::string t = "ra" + std::to_string(i);
            emb2.overrides[t] = {1.0F, 0.0F};
            leaves2.push_back(maintain::LeafInput{t});
        }
        for (int i = 0; i < 6; ++i) {
            std::string t = "rb" + std::to_string(i);
            emb2.overrides[t] = {0.0F, 1.0F};
            leaves2.push_back(maintain::LeafInput{t});
        }
        emb2.overrides["ok"] = {0.5F, 0.5F};
        FakeLLM llm2({"ok", "ok", "ok"});
        maintain::BuildOptions bopts2;
        bopts2.k_neighbors = 6;
        bopts2.resolution = 1.0F;
        bopts2.max_concurrency = 1;
        auto built2 = maintain::build_tree(leaves2, emb2, llm2, sql_store2, bopts2);
        core::Tree tree2 = built2.tree;
        maintain::HierarchyState hs2 =
            sql_store2.load_hierarchy_state(tree2, store::OracleIdSpace::SavedArena);
        const maintain::HierarchyState old_hs = hs2;
        // Level-1 members = [P_A, P_B]; find P_B (the b-cluster parent).
        core::NodeId p_b2 = std::numeric_limits<core::NodeId>::max();
        for (const core::NodeId id : old_hs.levels[1].member_ids) {
            if (!tree2.node(id).is_leaf && tree2.node(id).child_ids.size() == 6 &&
                tree2.node(tree2.node(id).child_ids.front()).text.rfind("rb", 0) == 0) {
                p_b2 = id;
            }
        }
        CHECK(p_b2 != std::numeric_limits<core::NodeId>::max(), "found b-cluster parent", "g4-pb");
        // Insert one a-cluster leaf.
        core::Node nl2;
        nl2.text = "ra_new";
        nl2.is_leaf = true;
        nl2.own_embedding = make_emb({1.0F, 0.0F});
        tree2.add_node(std::move(nl2));
        tree2.node(tree2.root()).child_ids.push_back(tree2.size() - 1);
        maintain::MaintainOptions mopts2;
        mopts2.k_neighbors = 6;
        mopts2.resolution = 1.0F;
        (void)maintain::incremental_rebuild(tree2, hs2, emb2, mopts2, 2);
        // The untouched community's final_part values are identical to before.
        const std::vector<std::size_t> &old_comm = old_hs.levels[0].community_assignment;
        const std::vector<std::size_t> &new_comm = hs2.levels[0].community_assignment;
        const std::vector<core::NodeId> &old_mids = old_hs.levels[0].member_ids;
        const std::vector<core::NodeId> &new_mids = hs2.levels[0].member_ids;
        bool b_unchanged = true;
        for (std::size_t p = 0; p < old_mids.size(); ++p) {
            if (tree2.node(old_mids[p]).text.rfind("rb", 0) != 0) continue;
            const auto it = std::find(new_mids.begin(), new_mids.end(), old_mids[p]);
            if (it == new_mids.end()) {
                b_unchanged = false;
                break;
            }
            const std::size_t q = static_cast<std::size_t>(it - new_mids.begin());
            if (old_comm[p] != new_comm[q]) b_unchanged = false;
        }
        CHECK(b_unchanged, "untouched community's final_part identical", "g4-reuse");
        CHECK(std::find(hs2.levels[1].member_ids.begin(), hs2.levels[1].member_ids.end(), p_b2) !=
                  hs2.levels[1].member_ids.end(),
              "untouched community's parent arena node preserved", "g4-reuse-parent");
    }
}

// -----------------------------------------------------------------------------------
// G5 faithfulness reuse: S_A 70 vs S_B 55 -> S_A reused; both <60 -> Empty;
// identical children 65 -> direct copy gated. Current state: the former-parent
// candidate set is disabled (kFormerParentReuseEnabled = false), so the gate
// never reuses a former summary; the identical-children fast-path is ACTIVE but
// this rebuild produces NO identical-text children (the new a-cluster parent's
// children "ra0".."ra3","extra" are all distinct; the rebuilt root's children
// "" vs "ok" differ) — so reused_cnt == 0 and empty_cnt == parents_created
// still hold. The faith_of_candidate unit checks stay (the helper is the gate
// the production path runs).
// -----------------------------------------------------------------------------------
void run_faithfulness_reuse() {
    // Direct faithfulness checks
    core::Embedding centroid = make_emb({0.5F, 0.5F});
    // Candidate A at {1,0}: cos 0.707 -> 71
    core::Embedding candA = make_emb({1.0F, 0.0F});
    auto fA = maintain::detail::faith_of_candidate(candA, centroid);
    CHECK(fA.has_value() && *fA == 71, "faith A should be 71", "g5-fa");
    // Candidate B rotated further: {0,-1} orthogonal-ish? {0,-1} vs {0.5,0.5}= dot -0.5
    // /1*0.707=-0.707=> -71
    core::Embedding candB = make_emb({0.0F, -1.0F});
    auto fB = maintain::detail::faith_of_candidate(candB, centroid);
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
    auto fl1 = maintain::detail::faith_of_candidate(low1, centroid);
    auto fl2 = maintain::detail::faith_of_candidate(low2, centroid);
    CHECK(fl1.has_value() && *fl1 < 60 && fl2.has_value() && *fl2 < 60, "both below 60 -> Empty",
          "g5-empty");

    // Identical children case: children both at {1,0} -> centroid {1,0} -> leaf faith 100
    core::Embedding child = make_emb({1.0F, 0.0F});
    core::Embedding cent_same = make_emb({1.0F, 0.0F});
    auto f_same = maintain::detail::faith_of_candidate(child, cent_same);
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
    auto hs = sql_store.load_hierarchy_state(tree, store::OracleIdSpace::SavedArena);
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
    // Every NEW non-wrapper parent goes through the faithfulness gate exactly
    // once: reused + empty == parents_created. Preserved parents are NOT new,
    // so they are not counted in either stat (nor in parents_created).
    CHECK(res.reused_nodes + res.empty_nodes == res.parents_created,
          "every new parent is reused or empty (preserved parents uncounted)", "g5-gate-cover");
    CHECK(res.empty_nodes + res.reused_nodes <= res.parents_created + res.wrappers_created,
          "empty+reused bounded", "g5-bounded");
    CHECK(res.reused_nodes >= 1 || res.empty_nodes >= 1,
          "faithfulness gate produced reuse or empty", "g5-reuse");
    // Former-parent reuse disabled; the identical-children fast-path is active
    // but this scenario has no identical-text children, so nothing is reused.
    CHECK(res.reused_nodes == 0,
          "former-parent reuse disabled + no identical-text children -> reused 0",
          "g5-reuse-disabled");
    // TODO: verify lowest NodeId tie-break by inspecting reused node identity — see
    // faithfulness spec ADR-0023 §faithfulness-gate (argmax tie lowest id).
}

// -----------------------------------------------------------------------------------
// G13 identical-children fast-path (ADR-0023 Decision 6): a plural community
// whose children all carry the same NON-empty text is the same citizen as the
// wrapper — the reuse gate copies the shared child's text + embedding verbatim
// (zero LLM work) instead of taking the Empty contract. Four leaves with the
// SAME text and the SAME embedding, rebuilt from an EMPTY oracle (no parent
// preservation, no former-parent candidates): both new internals — the 4-leaf
// parent and the degenerate root (a 1-child internal over the reused parent) —
// must be reused (faith cos({1,0},{1,0}) = 100 >= 60). The Empty-text guard is
// covered by the tools_test maintain scenarios (communities of all-new Empty
// parents are NOT reused).
// -----------------------------------------------------------------------------------
void run_identical_children_fast_path() {
    core::Tree tree;
    core::Node r;
    r.text = "root";
    r.is_leaf = false;
    r.own_embedding = make_emb({1.0F, 0.0F});
    r.subtree_depth = 1;
    tree.add_node(std::move(r));  // id 0 (orphaned by the rebuild)
    for (int i = 0; i < 4; ++i) {
        core::Node leaf;
        leaf.text = "shared fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({1.0F, 0.0F});
        leaf.subtree_depth = 0;
        tree.add_node(std::move(leaf));
        tree.node(0).child_ids.push_back(static_cast<core::NodeId>(i + 1));
    }
    tree.set_root(0);

    maintain::HierarchyState hs;  // empty oracle -> full rebuild (delegate path)
    FakeEmbedder emb(2);
    maintain::MaintainOptions mopts;
    mopts.k_neighbors = 4;
    mopts.resolution = 1.0F;
    mopts.faithfulness_threshold = 60;
    auto res = maintain::incremental_rebuild(tree, hs, emb, mopts, 2);

    // Both new internals (the 4-leaf parent + the degenerate root) are reused via
    // the identical-children fast-path; none takes the Empty contract.
    CHECK(res.reused_nodes >= 1, "identical-children fast-path must fire", "g13-reused");
    CHECK(res.empty_nodes == 0, "no Empty contract when every new parent is reused", "g13-empty");
    CHECK(res.reused_nodes + res.empty_nodes == res.parents_created,
          "every new parent is reused or empty", "g13-cover");

    // The level-0 parent over the four identical leaves carries the shared text
    // and the shared embedding verbatim.
    core::NodeId shared_parent = std::numeric_limits<core::NodeId>::max();
    for (const core::NodeId id : hs.levels[0].parent_ids) {
        const core::Node &n = tree.node(id);
        if (!n.is_leaf && n.child_ids.size() == 4) shared_parent = id;
    }
    CHECK(shared_parent != std::numeric_limits<core::NodeId>::max(), "found the 4-leaf parent",
          "g13-parent");
    CHECK(tree.node(shared_parent).text == "shared fact",
          "reused parent text == the shared child text", "g13-text");
    CHECK(emb_approx(tree.node(shared_parent).own_embedding, make_emb({1.0F, 0.0F})),
          "reused parent own_embedding == the shared child's embedding", "g13-emb");

    // The rebuilt root (a 1-child internal over the reused parent) is reused too.
    CHECK(tree.node(tree.root()).text == "shared fact", "the rebuilt root copies the shared text",
          "g13-root-text");
}

// -----------------------------------------------------------------------------------
// G6 save_tree_with_hierarchy round-trip via TempDb
// -----------------------------------------------------------------------------------
void run_hierarchy_roundtrip() {
    const TempDb db;
    {
        store::SqliteTreeStore sql_store(db.path);
        // root(0) -> parents {5, 6} -> leaves {1..4}. The oracle below references
        // member_ids/parent_ids that MUST exist in the persisted nodes table: the
        // store translates stored ids through the load remap (the loader builds a
        // dense arena) and treats an oracle referencing a node that is not among
        // the saved rows as untranslatable, returning an EMPTY state
        // (sqlite_tree_store.cpp, load_hierarchy_state).
        core::Tree t;
        core::Node r;
        r.text = "root";
        r.is_leaf = false;
        r.own_embedding = make_emb({0.1F, 0.2F});
        r.fidelity = {0.0F, 0.0F};
        r.subtree_depth = 2;
        t.add_node(std::move(r));
        for (int i = 0; i < 4; ++i) {
            core::Node leaf;
            leaf.text = "leaf" + std::to_string(i);
            leaf.is_leaf = true;
            leaf.own_embedding = make_emb({float(i), float(i) * 0.5F});
            leaf.subtree_depth = 0;
            t.add_node(std::move(leaf));
        }
        for (int i = 0; i < 2; ++i) {
            core::Node parent;
            parent.text = "P" + std::to_string(i + 1);
            parent.is_leaf = false;
            parent.own_embedding =
                make_emb(i == 0 ? std::vector<float>{0.3F, 0.1F} : std::vector<float>{0.2F, 0.4F});
            parent.fidelity = {0.0F, 0.0F};
            parent.subtree_depth = 1;
            t.add_node(std::move(parent));
        }
        t.node(0).child_ids = {5, 6};
        t.node(5).child_ids = {1, 2};
        t.node(6).child_ids = {3, 4};
        t.set_root(0);

        maintain::HierarchyState hs;
        maintain::PerLevelHierarchyState l0;
        l0.community_assignment = {0, 0, 1, 1};
        l0.knn_adjacency = {{{1, 0.9F}}, {{0, 0.9F}}, {{3, 0.8F}}, {{2, 0.8F}}};
        l0.height = 0;
        // New per-level incremental fields (ADR-0023 structural-gap closure):
        // level 0's member_centroids stay EMPTY (derived from the tree).
        l0.member_ids = {1, 2, 3, 4};
        l0.parent_ids = {5, 6};  // the level-1 members
        l0.leiden_assignment = {0, 0, 1, 1};
        maintain::PerLevelHierarchyState l1;
        l1.community_assignment = {0, 0};
        l1.knn_adjacency = {{{1, 0.5F}}, {{0, 0.5F}}};
        l1.height = 1;
        l1.member_ids = {5, 6};
        l1.parent_ids = {0};  // the final root level = {root}
        l1.leiden_assignment = {0, 0};
        l1.member_centroids = {make_emb({0.3F, 0.1F}), make_emb({0.2F, 0.4F})};
        hs.levels.push_back(std::move(l0));
        hs.levels.push_back(std::move(l1));

        sql_store.save_tree_with_hierarchy(t, hs);

        auto loaded_hs = sql_store.load_hierarchy_state(t, store::OracleIdSpace::SavedArena);
        CHECK(loaded_hs.levels.size() == 2, "roundtrip levels size 2", "g6-size");
        CHECK(loaded_hs.levels[0].community_assignment == hs.levels[0].community_assignment,
              "community_assignment bit-exact", "g6-comm");
        CHECK(loaded_hs.levels[0].member_ids == hs.levels[0].member_ids, "member_ids bit-exact",
              "g6-mids");
        CHECK(loaded_hs.levels[0].parent_ids == hs.levels[0].parent_ids, "parent_ids bit-exact",
              "g6-pids");
        CHECK(loaded_hs.levels[0].leiden_assignment == hs.levels[0].leiden_assignment,
              "leiden_assignment bit-exact", "g6-leiden");
        CHECK(loaded_hs.levels[0].member_centroids.empty(), "level-0 member_centroids stay empty",
              "g6-mc0");
        CHECK(loaded_hs.levels[1].member_centroids.size() == hs.levels[1].member_centroids.size(),
              "level-1 member_centroids size", "g6-mc1");
        for (std::size_t i = 0; i < hs.levels[1].member_centroids.size(); ++i) {
            CHECK(bit_exact_floats(loaded_hs.levels[1].member_centroids[i].values,
                                   hs.levels[1].member_centroids[i].values),
                  "level-1 member_centroids bit-exact", "g6-mc1b");
        }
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
        auto hs2 = reader.load_hierarchy_state(t, store::OracleIdSpace::SavedArena);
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
            hs = reader.load_hierarchy_state(t, store::OracleIdSpace::SavedArena);
        } catch (...) {
            threw = true;
        }
        CHECK(!threw, "legacy DB must not throw", "g6-legacy");
        CHECK(hs.empty(), "legacy DB hierarchy empty", "g6-legacy2");
        // Empty save/load
        maintain::HierarchyState empty;
        writer.save_hierarchy_state(empty);
        auto hs3 = writer.load_hierarchy_state(t, store::OracleIdSpace::SavedArena);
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
            std::vector<std::size_t> old_pos(n, std::numeric_limits<std::size_t>::max());
            for (std::size_t i = 0; i < n - 3; ++i)
                old_pos[i] = i;
            const maintain::Graph old_g = maintain::knn_graph(old_cents, k);
            const maintain::Graph patched =
                maintain::patch_knn_graph(old_g, old_cents, full, old_pos, k);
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
            std::vector<std::size_t> old_pos(n);
            for (std::size_t i = 0; i < n; ++i)
                old_pos[i] = i;
            old_pos[n - 1] = std::numeric_limits<std::size_t>::max();
            const maintain::Graph old_g = maintain::knn_graph(old_cents, k);
            const maintain::Graph patched =
                maintain::patch_knn_graph(old_g, old_cents, full, old_pos, k);
            const maintain::Graph full_g = maintain::knn_graph(full, k);
            CHECK(graphs_match_within_tol(patched, full_g),
                  "spread dirty set patch must equal full knn_graph", "g7-multi-spread");
        }
        // (c) removal: two old vertices absent from the new list (their old
        // neighbors must be recomputed via the removed-neighbor rule).
        {
            std::vector<core::Embedding> removed;
            std::vector<std::size_t> old_pos;
            for (std::size_t i = 0; i < n; ++i) {
                if (i == 2 || i == n / 2) continue;
                removed.push_back(full[i]);
                old_pos.push_back(i);
            }
            const maintain::Graph old_g = maintain::knn_graph(full, k);
            const maintain::Graph patched =
                maintain::patch_knn_graph(old_g, full, removed, old_pos, k);
            const maintain::Graph full_g = maintain::knn_graph(removed, k);
            CHECK(graphs_match_within_tol(patched, full_g),
                  "removal patch must equal full knn_graph", "g7-multi-remove");
        }
        // (d) unchanged: identity mapping, no dirty at all (carry path only).
        {
            std::vector<std::size_t> old_pos(n);
            for (std::size_t i = 0; i < n; ++i)
                old_pos[i] = i;
            const maintain::Graph old_g = maintain::knn_graph(full, k);
            const maintain::Graph patched =
                maintain::patch_knn_graph(old_g, full, full, old_pos, k);
            const maintain::Graph full_g = maintain::knn_graph(full, k);
            CHECK(graphs_match_within_tol(patched, full_g),
                  "unchanged patch must equal full knn_graph", "g7-multi-unchanged");
        }
    }
}

// -----------------------------------------------------------------------------------
// G8 patch-through-rebuild equivalence: inserting leaves through the incremental
// path (insert_leaf -> full rebuild with EMPTY oracle -> 3 more inserts -> G1
// patched per-level rebuild) must produce the same reachable structure (per-node
// text + child_ids, canonicalized by text since arena ids differ) as a fresh tree
// with all leaves inserted and a single full rebuild — i.e. incremental_rebuild
// with an EMPTY oracle is bit-identical to the full cluster_hierarchy path, and
// the patched incremental path reproduces it exactly.
//
// K = 100: the G1 patch gate only fires when affected_count <= max(1, leaves/32);
// with 3 inserts that needs leaves.size() >= 96, so K = 100 makes the second
// rebuild genuinely patched. Leaf "p0" is placed on the unit x-axis and every
// other leaf in the orthogonal 7-dim subspace, so the reuse gate's candidates
// (root 0 emb = p0's embedding, and later the first rebuild's parents, all of
// whose centroids stay in the subspace) have cosine 0 vs every parent centroid —
// no former-parent reuse fires (candidates have cosine 0): every NON-wrapper
// internal text is "" in both arms, while wrappers carry their leaf's text
// verbatim in both arms (fusion), so the text-canonicalized comparison is exact.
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
        // Wrapper fusion (ADR-0023 Decision 6): a wrapper carries its leaf
        // child's text verbatim (create_wrapper's copy), so the canonical form
        // compares wrapper text like any other internal node.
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
        CHECK(hs.levels[0].knn_adjacency.size() == kBase, "hierarchy level-0 covers the K leaves",
              "g8-hs0");
        for (std::size_t i = 0; i < kExtra; ++i) {
            const std::string t = "x" + std::to_string(i);
            add_override(emb, t, kBase + i);
            (void)maintain::insert_leaf(tree, emb, sql_store, t, maintain::InsertOptions{});
        }
        // G1 patch gate: affected_count = 3 <= max(1, 103/32 = 3), so level 0
        // (and, per-level, every dirty level above) is patched incrementally.
        const maintain::IncrementalRebuildResult r2 =
            maintain::incremental_rebuild(tree, hs, emb, mopts, kDim);
        CHECK(r2.levels_rebuilt >= 1, "second rebuild runs (patched path)", "g8-r2");
        CHECK(hs.levels[0].knn_adjacency.size() == kBase + kExtra,
              "hierarchy level-0 covers all leaves after the patched rebuild", "g8-hs1");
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
        CHECK(canonical_text_tree(tree2) == inc_canon,
              "patched incremental rebuild == full rebuild (identical reachable structure)",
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
    maintain::HierarchyState hs =
        sql_store.load_hierarchy_state(tree, store::OracleIdSpace::SavedArena);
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

    // patch_knn_graph: old_pos_of_new size mismatch falls back to a full
    // recompute (contract violation handled without a throw, bit-identical).
    {
        std::vector<core::Embedding> cents = {make_emb({1.0F, 0.0F}), make_emb({0.0F, 1.0F}),
                                              make_emb({0.5F, 0.5F})};
        const maintain::Graph og = maintain::knn_graph({cents[0], cents[1]}, 2);
        std::vector<std::size_t> bad = {0, 1};  // wrong size vs 3 new vertices
        bool threw2 = false;
        maintain::Graph g;
        try {
            g = maintain::patch_knn_graph(og, {cents[0], cents[1]}, cents, bad, 2);
        } catch (...) {
            threw2 = true;
        }
        CHECK(!threw2 && graph_equal(g, maintain::knn_graph(cents, 2)),
              "old_pos size mismatch falls back to full knn_graph", "err-patch-size");
    }

    // incremental_rebuild with an INVALID old oracle record (member_ids set but
    // community_assignment misaligned) must not crash: the record is treated as
    // absent and the level is fully reclustered.
    {
        const TempDb db;
        store::SqliteTreeStore sql_store(db.path);
        FakeEmbedder emb3(2);
        for (int i = 0; i < 4; ++i) {
            std::string t2 = "ea" + std::to_string(i);
            emb3.overrides[t2] = {1.0F, 0.0F};
        }
        for (int i = 0; i < 4; ++i) {
            std::string t2 = "eb" + std::to_string(i);
            emb3.overrides[t2] = {0.0F, 1.0F};
        }
        emb3.overrides["ok"] = {0.5F, 0.5F};
        FakeLLM llm3({"ok", "ok", "ok"});
        maintain::BuildOptions bopts3;
        bopts3.k_neighbors = 4;
        auto built3 = maintain::build_tree(
            std::vector<maintain::LeafInput>{
                {"ea0"}, {"ea1"}, {"ea2"}, {"ea3"}, {"eb0"}, {"eb1"}, {"eb2"}, {"eb3"}},
            emb3, llm3, sql_store, bopts3);
        core::Tree tree3 = built3.tree;
        maintain::HierarchyState hs3 =
            sql_store.load_hierarchy_state(tree3, store::OracleIdSpace::SavedArena);
        // Corrupt the record: member_ids unchanged but assignment misaligned.
        hs3.levels[0].community_assignment.resize(3);
        // The member set differs from the old member_ids only if a leaf changed;
        // a stale hierarchy next to a grown tree exercises the invalid-record
        // path (valid_record rejects the misaligned assignment).
        core::Node extra;
        extra.text = "extra";
        extra.is_leaf = true;
        extra.own_embedding = make_emb({1.0F, 0.0F});
        tree3.add_node(std::move(extra));
        tree3.node(tree3.root()).child_ids.push_back(tree3.size() - 1);
        maintain::MaintainOptions mopts3;
        mopts3.k_neighbors = 4;
        bool threw3 = false;
        maintain::IncrementalRebuildResult res3;
        try {
            res3 = maintain::incremental_rebuild(tree3, hs3, emb3, mopts3, 2);
        } catch (...) {
            threw3 = true;
        }
        CHECK(!threw3 && res3.levels_rebuilt >= 1,
              "invalid old record -> full recluster without a crash", "err-old-invalid");
    }
}

// -----------------------------------------------------------------------------------
// G11 preservation after a single insert (ADR-0023 structural-gap closure): one
// new leaf into the a-cluster preserves the untouched b-cluster's parent arena
// node (id, text, child_ids) and creates exactly one new level-0 parent plus
// the new root.
// -----------------------------------------------------------------------------------
void run_preservation_after_single_insert() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    std::vector<maintain::LeafInput> leaves;
    for (int i = 0; i < 4; ++i) {
        std::string t = "pa" + std::to_string(i);
        emb.overrides[t] = {1.0F, 0.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    for (int i = 0; i < 4; ++i) {
        std::string t = "pb" + std::to_string(i);
        emb.overrides[t] = {0.0F, 1.0F};
        leaves.push_back(maintain::LeafInput{t});
    }
    emb.overrides["ok"] = {0.5F, 0.5F};
    FakeLLM llm({"ok", "ok", "ok"});
    maintain::BuildOptions bopts;
    bopts.k_neighbors = 4;
    bopts.resolution = 1.0F;
    bopts.max_concurrency = 1;
    auto built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    core::Tree tree = built.tree;
    maintain::HierarchyState hs =
        sql_store.load_hierarchy_state(tree, store::OracleIdSpace::SavedArena);
    const maintain::HierarchyState old_hs = hs;
    // Level-1 members = [P_A, P_B]; identify P_B (children are the b leaves).
    core::NodeId p_b = std::numeric_limits<core::NodeId>::max();
    for (const core::NodeId id : old_hs.levels[1].member_ids) {
        const core::Node &n = tree.node(id);
        if (!n.is_leaf && n.child_ids.size() == 4 &&
            tree.node(n.child_ids.front()).text.rfind("pb", 0) == 0) {
            p_b = id;
        }
    }
    CHECK(p_b != std::numeric_limits<core::NodeId>::max(), "found the b-cluster parent", "pres-pb");
    const std::string p_b_text = tree.node(p_b).text;
    const std::vector<core::NodeId> p_b_children = tree.node(p_b).child_ids;
    // Insert one a-cluster leaf.
    core::Node nl;
    nl.text = "pa_new";
    nl.is_leaf = true;
    nl.own_embedding = make_emb({1.0F, 0.0F});
    tree.add_node(std::move(nl));
    tree.node(tree.root()).child_ids.push_back(tree.size() - 1);
    const std::size_t size_before = tree.size();
    maintain::MaintainOptions mopts;
    mopts.k_neighbors = 4;
    mopts.resolution = 1.0F;
    mopts.faithfulness_threshold = 60;
    auto res = maintain::incremental_rebuild(tree, hs, emb, mopts, 2);
    // The untouched community's parent is preserved: same arena id, same text,
    // same child_ids — no recreation, no LLM work.
    CHECK(std::find(hs.levels[1].member_ids.begin(), hs.levels[1].member_ids.end(), p_b) !=
              hs.levels[1].member_ids.end(),
          "preserved parent keeps its arena id", "pres-id");
    CHECK(tree.node(p_b).text == p_b_text, "preserved parent text unchanged", "pres-text");
    CHECK(tree.node(p_b).child_ids == p_b_children, "preserved parent children unchanged",
          "pres-children");
    // Exactly one new level-0 parent (the grown a-cluster) + one new root.
    CHECK(res.parents_created + res.wrappers_created == 2,
          "single insert creates one new parent + one new root", "pres-new");
    CHECK(tree.size() == size_before + 2, "arena grows by exactly 2", "pres-size");
    // The untouched community's final partition values are identical.
    bool b_unchanged = true;
    for (std::size_t p = 0; p < old_hs.levels[0].member_ids.size(); ++p) {
        if (tree.node(old_hs.levels[0].member_ids[p]).text.rfind("pb", 0) != 0) continue;
        const auto it = std::find(hs.levels[0].member_ids.begin(), hs.levels[0].member_ids.end(),
                                  old_hs.levels[0].member_ids[p]);
        if (it == hs.levels[0].member_ids.end()) {
            b_unchanged = false;
            break;
        }
        const std::size_t q = static_cast<std::size_t>(it - hs.levels[0].member_ids.begin());
        if (old_hs.levels[0].community_assignment[p] != hs.levels[0].community_assignment[q]) {
            b_unchanged = false;
        }
    }
    CHECK(b_unchanged, "untouched community's final_part identical", "pres-assign");
    // Preserved parents are not new: they are absent from the new-internal stats.
    CHECK(res.reused_nodes + res.empty_nodes == res.parents_created,
          "reuse gate covers only the newly created parents", "pres-gate");
}

// -----------------------------------------------------------------------------------
// G12 determinism of the incremental path: running incremental_rebuild twice on
// identical (tree, oracle) inputs produces identical trees AND identical oracles
// (member lists, assignments, parents, Leiden, centroids, adjacency, heights).
// -----------------------------------------------------------------------------------
void run_determinism_incremental() {
    const auto build_base = []() {
        const TempDb db;
        store::SqliteTreeStore sql_store(db.path);
        FakeEmbedder emb(2);
        for (int i = 0; i < 4; ++i) {
            std::string t = "da" + std::to_string(i);
            emb.overrides[t] = {1.0F, 0.0F};
        }
        for (int i = 0; i < 4; ++i) {
            std::string t = "db" + std::to_string(i);
            emb.overrides[t] = {0.0F, 1.0F};
        }
        emb.overrides["ok"] = {0.5F, 0.5F};
        FakeLLM llm({"ok", "ok", "ok"});
        maintain::BuildOptions bopts;
        bopts.k_neighbors = 4;
        bopts.resolution = 1.0F;
        bopts.max_concurrency = 1;
        auto built = maintain::build_tree(
            std::vector<maintain::LeafInput>{
                {"da0"}, {"da1"}, {"da2"}, {"da3"}, {"db0"}, {"db1"}, {"db2"}, {"db3"}},
            emb, llm, sql_store, bopts);
        return std::make_pair(built.tree, sql_store.load_hierarchy_state(
                                              built.tree, store::OracleIdSpace::SavedArena));
    };
    const auto [tree_a0, hs_a0] = build_base();
    const auto [tree_b0, hs_b0] = build_base();
    // Copyable, identical inputs (same arena ids, same oracle).
    core::Tree tree_a = tree_a0;
    core::Tree tree_b = tree_b0;
    maintain::HierarchyState hs_a = hs_a0;
    maintain::HierarchyState hs_b = hs_b0;
    const auto insert = [](core::Tree &tree) {
        core::Node nl;
        nl.text = "d_new";
        nl.is_leaf = true;
        nl.own_embedding = make_emb({1.0F, 0.0F});
        tree.add_node(std::move(nl));
        tree.node(tree.root()).child_ids.push_back(tree.size() - 1);
    };
    insert(tree_a);
    insert(tree_b);
    FakeEmbedder emb(2);
    maintain::MaintainOptions mopts;
    mopts.k_neighbors = 4;
    mopts.resolution = 1.0F;
    mopts.faithfulness_threshold = 60;
    (void)maintain::incremental_rebuild(tree_a, hs_a, emb, mopts, 2);
    (void)maintain::incremental_rebuild(tree_b, hs_b, emb, mopts, 2);
    CHECK(snapshot_tree(tree_a) == snapshot_tree(tree_b), "deterministic tree", "det-tree");
    CHECK(hs_a.levels.size() == hs_b.levels.size(), "deterministic level count", "det-levels");
    for (std::size_t lvl = 0; lvl < hs_a.levels.size(); ++lvl) {
        const auto &a = hs_a.levels[lvl];
        const auto &b = hs_b.levels[lvl];
        CHECK(a.member_ids == b.member_ids, "deterministic member_ids", "det-mids");
        CHECK(a.parent_ids == b.parent_ids, "deterministic parent_ids", "det-pids");
        CHECK(a.community_assignment == b.community_assignment, "deterministic assignment",
              "det-comm");
        CHECK(a.leiden_assignment == b.leiden_assignment, "deterministic leiden", "det-leiden");
        CHECK(a.height == b.height, "deterministic height", "det-height");
        CHECK(a.member_centroids.size() == b.member_centroids.size(),
              "deterministic centroid count", "det-mc");
        for (std::size_t i = 0; i < a.member_centroids.size(); ++i) {
            CHECK(bit_exact_floats(a.member_centroids[i].values, b.member_centroids[i].values),
                  "deterministic member_centroids", "det-mcb");
        }
        CHECK(a.knn_adjacency == b.knn_adjacency, "deterministic knn_adjacency", "det-adj");
    }
}

}  // namespace

int main() {
    run_patch_parity();
    run_dirty_propagation();
    run_interval_carry();
    run_natural_subcluster();
    run_faithfulness_reuse();
    run_identical_children_fast_path();
    run_hierarchy_roundtrip();
    run_multi_dirty_patch_identity();
    run_patch_through_rebuild_equivalence();
    run_clean_skip();
    run_error_contracts();
    run_preservation_after_single_insert();
    run_determinism_incremental();

    if (g_failures == 0) {
        std::printf("setr-maintain-incremental-rebuild-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-incremental-rebuild-test: %d CHECK(S) FAILED\n",
                 g_failures);
    return EXIT_FAILURE;
}
