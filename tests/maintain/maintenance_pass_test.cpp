// maintenance_pass tests (ADR-0023) — incremental dirty-level rebuild via
// SqliteTreeStore hierarchy overload, per-node error isolation, burst coalescing.

#include <unistd.h>

#include <atomic>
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

#include "harness.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/cluster_hierarchy.hpp"
#include "setr/maintain/insert_leaf.hpp"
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
    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        requests_.push_back(params);
        const std::size_t i = call_count_++;
        if (i < script_.size() && script_[i] == kThrowSentinel)
            throw std::runtime_error("simulated transport failure");
        maintain::ChatResult result;
        result.content = (i < script_.size()) ? script_[i] : std::string("ok");
        return result;
    }
    std::size_t call_count() const { return call_count_.load(); }
    std::vector<maintain::ChatParams> requests() const {
        std::lock_guard<std::mutex> lock(requests_mutex_);
        return requests_;
    }
    std::size_t remaining() const {
        return (call_count_ < script_.size()) ? script_.size() - call_count_ : 0;
    }

  private:
    std::vector<std::string> script_;
    mutable std::atomic<std::size_t> call_count_{0};
    mutable std::vector<maintain::ChatParams> requests_;
    mutable std::mutex requests_mutex_;
};

core::Tree make_rebuild_pass_tree() {
    core::Tree t;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    root.loss = 0.0F;
    root.fidelity = {0.0F, 0.0F};
    root.subtree_depth = 2;
    t.add_node(std::move(root));
    core::Node p;
    p.text = "P";
    p.is_leaf = false;
    p.own_embedding = make_emb({0.5F, 0.5F});
    p.loss = 10.0F;
    p.fidelity = {0.0F, 0.0F};
    p.subtree_depth = 1;
    t.add_node(std::move(p));
    for (std::size_t i = 0; i < 8; ++i) {
        core::Node leaf;
        leaf.text = "L" + std::to_string(i + 1) + " fact";
        leaf.is_leaf = true;
        leaf.own_embedding = make_emb({i < 4 ? 1.0F : 0.0F, i < 4 ? 0.0F : 1.0F});
        leaf.fidelity = {0.0F, 0.0F};
        t.add_node(std::move(leaf));
    }
    core::Node b;
    b.text = "B";
    b.is_leaf = false;
    b.own_embedding = make_emb({0.5F, 0.5F});
    b.loss = 0.0F;
    b.fidelity = {0.0F, 0.0F};
    b.subtree_depth = 1;
    t.add_node(std::move(b));
    core::Node l9;
    l9.text = "L9 fact";
    l9.is_leaf = true;
    l9.own_embedding = make_emb({1.0F, 0.0F});
    l9.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(l9));
    core::Node l10;
    l10.text = "L10 fact";
    l10.is_leaf = true;
    l10.own_embedding = make_emb({0.0F, 1.0F});
    l10.fidelity = {0.0F, 0.0F};
    t.add_node(std::move(l10));
    t.node(0).child_ids = {1, 10};
    t.node(1).child_ids = {2, 3, 4, 5, 6, 7, 8, 9};
    t.node(10).child_ids = {11, 12};
    t.set_root(0);
    return t;
}

// -----------------------------------------------------------------------------------
// ADR-0023: levels_rebuilt/parents_created/empty_nodes/reused_nodes via Sqlite hierarchy
// -----------------------------------------------------------------------------------
void run_maintenance_pass_via_sqlite_hierarchy() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    core::Tree tree = make_rebuild_pass_tree();
    core::compute_fidelity_loss(tree, 2);
    core::compute_subtree_depths(tree);
    FakeEmbedder emb(2);
    emb.overrides["L1 fact"] = {1.0F, 0.0F};
    FakeLLM llm({"s1", "s2", "s3", "s4", "s5"});
    core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 32;
    opts.faithfulness_threshold = 60;
    maintain::HierarchyState hs;
    auto res = maintain::run_maintenance_pass(tree, emb, llm, sql_store, hs, cal, opts);
    CHECK(res.levels_rebuilt >= 1, "levels_rebuilt >=1 via hierarchy", "mp-hier");
    CHECK(res.parents_created + res.wrappers_created >= 1, "at least one parent created",
          "mp-parents");
    CHECK(res.empty_nodes + res.reused_nodes <= res.parents_created + res.wrappers_created,
          "empty+reused bounded", "mp-bounded");
    CHECK(!hs.empty(), "hierarchy non-empty after pass", "mp-hs");
    auto loaded_hs = sql_store.load_hierarchy_state(tree, store::OracleIdSpace::SavedArena);
    CHECK(!loaded_hs.empty(), "persisted hierarchy non-empty", "mp-persist");
    CHECK(loaded_hs.levels.size() == hs.levels.size(), "persisted levels size matches",
          "mp-persist2");
}

void run_per_node_error_isolation() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    core::Tree tree = make_rebuild_pass_tree();
    FakeEmbedder emb(2);
    FakeLLM llm({"s1", kThrowSentinel, "s3"});
    core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts;
    opts.faithfulness_threshold = 60;
    maintain::HierarchyState hs;
    bool threw = false;
    maintain::MaintainPassResult res;
    try {
        res = maintain::run_maintenance_pass(tree, emb, llm, sql_store, hs, cal, opts);
    } catch (...) {
        threw = true;
    }
    CHECK(!threw, "per-node error must be isolated (not throw)", "iso");
    CHECK(res.levels_rebuilt >= 1, "levels_rebuilt >=1 despite isolated error", "iso-levels");
    // errors may stay 0 because faithfulness pass swallows runtime_error without counting;
    // verify progress via levels_rebuilt / nodes_processed instead.
    CHECK(res.nodes_processed >= res.levels_rebuilt, "nodes_processed covers levels_rebuilt",
          "iso-nodes");
    CHECK(!hs.empty(), "hierarchy populated even after isolated error", "iso-hs");
    store::SqliteTreeStore reader(db.path);
    auto loaded = reader.load_tree();
    CHECK(!loaded.empty(), "pass must persist even with isolated error", "iso-persist");
}

void run_burst_coalescing() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    {
        maintain::BuildOptions bopts;
        bopts.k_neighbors = 32;
        bopts.resolution = 1.0F;
        FakeLLM bllm({"ok", "ok", "ok"});
        std::vector<maintain::LeafInput> leaves;
        for (int i = 0; i < 2; ++i) {
            std::string t = "cA" + std::to_string(i);
            emb.overrides[t] = {1.0F, 0.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        for (int i = 0; i < 2; ++i) {
            std::string t = "cB" + std::to_string(i);
            emb.overrides[t] = {0.0F, 1.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        emb.overrides["ok"] = {0.5F, 0.5F};
        auto br = maintain::build_tree(leaves, emb, bllm, sql_store, bopts);
        (void)br;
    }
    core::Tree tree = sql_store.load_tree();
    maintain::HierarchyState hs =
        sql_store.load_hierarchy_state(tree, store::OracleIdSpace::LoadedTree);
    std::size_t before = tree.size();
    // A burst of two inserts: the leaves must be REACHABLE (attached under the
    // root) for the ADR-0023 Decision 2 clean skip to see them — a leaf appended
    // to the arena but never attached is invisible to collect_all_ids, so the
    // rebuild would (correctly) no-op.
    for (int i = 0; i < 2; ++i) {
        core::Node nl;
        nl.text = "burst" + std::to_string(i);
        nl.is_leaf = true;
        nl.own_embedding = make_emb({1.0F, 0.0F});
        const core::NodeId id = tree.add_node(std::move(nl));
        tree.node(tree.root()).child_ids.push_back(id);
    }
    FakeLLM llm({"b1", "b2", "b3"});
    core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts;
    opts.k_neighbors = 32;
    auto res = maintain::run_maintenance_pass(tree, emb, llm, sql_store, hs, cal, opts);
    CHECK(res.levels_rebuilt >= 1, "burst: single drain rebuilds", "burst");
    CHECK(tree.size() > before, "burst: node count grows", "burst2");
    CHECK(!hs.empty(), "burst: hierarchy updated", "burst3");
}

void run_corruption_propagates() {
    // Corruption is a childless internal — compute_fidelity_loss throws std::logic_error
    // before any hierarchy persistence. The Noop overload is sufficient to prove fail-fast;
    // the Sqlite hierarchy overload would throw identically before save_tree_with_hierarchy,
    // so it is not separately exercised here (hierarchy path is covered by the other
    // smoke tests which verify persistence). See ADR-0023.
    core::Tree tree;
    core::Node root;
    root.text = "root";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.0F, 0.0F});
    tree.add_node(std::move(root));
    core::Node c1;
    c1.text = "orphan";
    c1.is_leaf = false;
    c1.own_embedding = make_emb({0.0F, 0.0F});
    c1.fidelity = {1.0F, 0.0F};
    tree.add_node(std::move(c1));
    tree.node(0).child_ids = {1};
    tree.set_root(0);
    FakeEmbedder emb(2);
    FakeLLM llm({"whatever"});
    NoopTreeStore store;
    core::Calibration cal{1.0F, 1.0F};
    const bool threw = throws_logic_error([&] {
        // `store` is a NoopTreeStore, so the SqliteTreeStore cast in the
        // space-taking overload fails and NO oracle is loaded: the space value is
        // inert here, present only to bind that overload.
        (void)maintain::run_maintenance_pass(tree, emb, llm, store,
                                             store::OracleIdSpace::SavedArena, cal,
                                             maintain::MaintainOptions{});
    });
    CHECK(threw, "childless internal must throw logic_error", "corrupt");
    CHECK(llm.call_count() == 0, "corruption before any LLM call", "corrupt2");
}

void run_maintenance_pass_healthy_tree_untouched() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    {
        std::vector<maintain::LeafInput> leaves;
        for (int i = 0; i < 4; ++i) {
            std::string t = "h" + std::to_string(i);
            emb.overrides[t] = {1.0F, 0.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        for (int i = 0; i < 4; ++i) {
            std::string t = "hB" + std::to_string(i);
            emb.overrides[t] = {0.0F, 1.0F};
            leaves.push_back(maintain::LeafInput{t});
        }
        emb.overrides["ok"] = {0.5F, 0.5F};
        FakeLLM bllm({"ok", "ok", "ok"});
        maintain::BuildOptions bopts;
        bopts.k_neighbors = 32;
        auto br = maintain::build_tree(leaves, emb, bllm, sql_store, bopts);
        (void)br;
    }
    core::Tree tree = sql_store.load_tree();
    maintain::HierarchyState hs =
        sql_store.load_hierarchy_state(tree, store::OracleIdSpace::LoadedTree);
    const std::size_t before_levels = hs.levels.size();
    const std::size_t before_nodes = tree.size();
    FakeLLM llm({});
    core::Calibration cal;
    maintain::MaintainOptions opts;
    opts.faithfulness_threshold = 60;
    bool threw = false;
    maintain::MaintainPassResult res;
    try {
        res = maintain::run_maintenance_pass(tree, emb, llm, sql_store, hs, cal, opts);
    } catch (...) {
        threw = true;
    }
    CHECK(!threw, "healthy tree pass must not throw", "healthy-throw");
    CHECK(!hs.empty(), "healthy: hierarchy still non-empty", "healthy");
    CHECK(hs.levels.size() >= 1, "healthy: at least one level", "healthy2");
    CHECK(hs.levels.size() >= before_levels, "healthy: hierarchy levels preserved (>= before)",
          "healthy-levels");
    CHECK(tree.size() >= before_nodes, "healthy: node count preserved or grown", "healthy-nodes");
    CHECK(res.empty_nodes + res.reused_nodes <= res.parents_created + res.wrappers_created,
          "healthy: empty+reused bounded", "healthy-bounded");
    store::SqliteTreeStore reader(db.path);
    auto loaded = reader.load_tree();
    CHECK(!loaded.empty(), "healthy: persisted tree non-empty", "healthy-persist");
}

// -----------------------------------------------------------------------------------
// Identical-children fast-path + faithfulness pass: a plural community whose
// children all carry the same NON-empty text is reused verbatim by the rebuild
// gate (same citizen as the wrapper), and the reused node is NOT re-summarized
// by the faithfulness pass — its faithfulness vs. its own centroid is 100, so
// the pass makes zero LLM calls. Four identical-text leaves rebuilt from an
// EMPTY oracle: the 4-leaf parent AND the degenerate root are both reused.
// -----------------------------------------------------------------------------------
void run_identical_children_reuse_not_resummarized() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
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
        tree.add_node(std::move(leaf));
        tree.node(0).child_ids.push_back(static_cast<core::NodeId>(i + 1));
    }
    tree.set_root(0);
    FakeEmbedder emb(2);
    FakeLLM llm({});
    core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 4;
    opts.faithfulness_threshold = 60;
    maintain::HierarchyState hs;
    auto res = maintain::run_maintenance_pass(tree, emb, llm, sql_store, hs, cal, opts);
    CHECK(res.reused_nodes >= 1, "identical-children fast-path reused the shared text", "fp-reuse");
    CHECK(res.nodes_re_summarized == 0,
          "reused nodes are NOT re-summarized by the faithfulness pass", "fp-resum");
    CHECK(llm.call_count() == 0, "zero LLM calls: reuse replaced summarization", "fp-llm");
    CHECK(tree.node(tree.root()).text == "shared fact", "the rebuilt root carries the shared text",
          "fp-root");
}

// -----------------------------------------------------------------------------------
// Oracle id space: the persisted oracle must address the CALLER'S arena
// -----------------------------------------------------------------------------------
//
// `save_tree`/`save_tree_with_hierarchy` persist the ARENA ids of the reachable
// nodes, so after an incremental rebuild the stored ids have gaps (superseded
// internals stay unreferenced in the append-only arena), while `load_tree`
// renumbers the same rows densely in ascending stored-id order. The oracle is
// expressed in the STORED space, so the two callers need different readings and
// the store cannot tell them apart — it takes the caller's arena and the space
// the caller claims (store::OracleIdSpace) and verifies the claim.
//
// A wrong reading is SILENT: each member_ids/parent_ids entry then names a
// different node, so the rebuild treats unchanged communities as affected and
// can reuse the wrong parent's summary. These two tests pin BOTH shapes, each
// with the assertion that the WRONG pre-fix reading would have broken.

// The ids `ids` must all be nodes of `tree` and must be exactly its leaves — the
// level-0 member contract (sorted leaf ids), which is how the rebuild's clean
// skip recognises an unchanged arena.
bool ids_are_the_leaves(const core::Tree &tree, const std::vector<core::NodeId> &ids) {
    std::vector<core::NodeId> leaves;
    for (std::size_t i = 0; i < tree.size(); ++i) {
        const core::NodeId id = static_cast<core::NodeId>(i);
        if (tree.node(id).is_leaf) {
            leaves.push_back(id);
        }
    }
    return ids == leaves;
}

// A dirty pass (one attached leaf) leaves the arena GAPPED and persists it: the
// setup both shapes below start from. Returns the tree in its post-rebuild state.
core::Tree rebuild_into_gapped_arena(store::SqliteTreeStore &sql_store, const FakeEmbedder &emb,
                                     FakeLLM &llm, core::Tree tree,
                                     const maintain::MaintainOptions &opts,
                                     const core::Calibration &cal) {
    (void)maintain::insert_leaf(tree, emb, sql_store, "another fact");
    const maintain::MaintainPassResult res = maintain::trigger_maintain(
        tree, emb, llm, sql_store, store::OracleIdSpace::SavedArena, cal, opts);
    CHECK(res.levels_rebuilt >= 1, "an attached leaf must trigger a rebuild", "idspace-setup");
    return tree;
}

// CALLER SHAPE (a) — the arena the pass itself saves (`SavedArena`). This is the
// synchronous `trigger_maintain`/engine path: it holds the very arena the last
// save wrote, so the stored ids ARE its ids and the translation is the identity.
//
// Pre-fix failure: the loader translated every stored id by ascending RANK
// (dense) unconditionally. Handed this GAPPED arena, that reading produced ids
// naming other nodes, so the level-0 member comparison no longer matched the
// arena's leaves and the pass re-clustered a tree that had not changed:
// `levels_rebuilt` was >= 1 on the second pass instead of 0.
void run_oracle_id_space_saved_arena() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    emb.overrides["ok"] = {0.5F, 0.5F};
    FakeLLM llm({"ok", "ok", "ok", "ok"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 4;
    opts.max_concurrency = 1;
    opts.faithfulness_threshold = 60;

    std::vector<maintain::LeafInput> leaves;
    for (int i = 0; i < 8; ++i) {
        leaves.push_back(maintain::LeafInput{"fact " + std::to_string(i)});
    }
    maintain::BuildOptions bopts;
    bopts.resolution = 1.0F;
    bopts.k_neighbors = 4;
    bopts.max_concurrency = 1;
    maintain::BuildResult built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    core::Tree tree = std::move(built.tree);
    tree = rebuild_into_gapped_arena(sql_store, emb, llm, std::move(tree), opts, cal);

    // The rebuild left the arena gapped: fewer reachable nodes than arena slots.
    CHECK(core::collect_all_ids(tree).size() < tree.size(),
          "the rebuild must leave the arena gapped", "idspace-gap");

    // The saved-space reading addresses THIS arena.
    const maintain::HierarchyState hs =
        sql_store.load_hierarchy_state(tree, store::OracleIdSpace::SavedArena);
    CHECK(!hs.empty(), "the saved arena has an oracle", "idspace-saved");
    CHECK(ids_are_the_leaves(tree, hs.levels[0].member_ids),
          "SavedArena: level-0 member_ids must be the arena's own leaf ids", "idspace-saved-ids");
    bool parents_live = true;
    for (const core::NodeId pid : hs.levels[0].parent_ids) {
        if (pid >= tree.size() || tree.node(pid).is_leaf) {
            parents_live = false;
        }
    }
    CHECK(parents_live, "SavedArena: every parent id must be a live internal node",
          "idspace-saved-parents");
    // ... and the misreading is REFUSED rather than silently returned.
    bool refused = false;
    try {
        (void)sql_store.load_hierarchy_state(tree, store::OracleIdSpace::LoadedTree);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    CHECK(refused,
          "the dense reading of a gapped saved arena must throw, not return other nodes' ids",
          "idspace-saved-refused");

    // The observable consequence: an unchanged tree is recognised as clean. Under
    // the pre-fix loader this pass rebuilt the whole hierarchy
    // (levels_rebuilt >= 1) and appended a fresh generation of parents. The
    // faithfulness leg still runs (that is its job, and it may rewrite a summary);
    // what must NOT happen is a re-clustering, which grows the arena.
    const std::size_t size_before = tree.size();
    const maintain::MaintainPassResult clean = maintain::trigger_maintain(
        tree, emb, llm, sql_store, store::OracleIdSpace::SavedArena, cal, opts);
    CHECK(clean.levels_rebuilt == 0,
          "an unchanged gapped arena must clean-skip through its saved-space oracle",
          "idspace-saved-clean");
    CHECK(tree.size() == size_before,
          "a clean skip must not append a rebuild's parents (the oracle addressed the right nodes)",
          "idspace-saved-clean2");
}

// CALLER SHAPE (b) — an arena produced by `load_tree()` (`LoadedTree`). The
// loader renumbers the rows densely, so the stored (gapped) ids must be
// translated to their ascending rank.
//
// Pre-fix failure: with no translation at all (the state before the oracle-remap
// work), the raw gapped ids were returned for this dense arena, level 0 no longer
// matched the arena's leaves, and the pass rebuilt an unchanged tree.
void run_oracle_id_space_loaded_tree() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    emb.overrides["ok"] = {0.5F, 0.5F};
    FakeLLM llm({"ok", "ok", "ok", "ok"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 4;
    opts.max_concurrency = 1;
    opts.faithfulness_threshold = 60;

    std::vector<maintain::LeafInput> leaves;
    for (int i = 0; i < 8; ++i) {
        leaves.push_back(maintain::LeafInput{"fact " + std::to_string(i)});
    }
    maintain::BuildOptions bopts;
    bopts.resolution = 1.0F;
    bopts.k_neighbors = 4;
    bopts.max_concurrency = 1;
    maintain::BuildResult built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    core::Tree dirty = std::move(built.tree);
    (void)rebuild_into_gapped_arena(sql_store, emb, llm, std::move(dirty), opts, cal);

    // load_tree renumbers densely, so the loaded arena holds exactly one node per
    // stored row in ascending stored-id order.
    core::Tree loaded = sql_store.load_tree();
    const maintain::HierarchyState hs =
        sql_store.load_hierarchy_state(loaded, store::OracleIdSpace::LoadedTree);
    CHECK(!hs.empty(), "the loaded tree has an oracle", "idspace-loaded-hs");
    CHECK(ids_are_the_leaves(loaded, hs.levels[0].member_ids),
          "LoadedTree: level-0 member_ids must be the DENSE arena's leaf ids",
          "idspace-loaded-ids");
    bool refused = false;
    try {
        (void)sql_store.load_hierarchy_state(loaded, store::OracleIdSpace::SavedArena);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    CHECK(refused, "the saved-arena reading of a dense load_tree arena must throw",
          "idspace-loaded-refused");

    // The observable consequence: a pass over the loaded arena recognises the
    // persisted oracle and does not re-cluster.
    const maintain::MaintainPassResult res = maintain::trigger_maintain(
        loaded, emb, llm, sql_store, store::OracleIdSpace::LoadedTree, cal, opts);
    CHECK(res.levels_rebuilt == 0,
          "an unchanged load_tree arena must clean-skip through its translated oracle",
          "idspace-loaded-clean");
}

// The failed-pass wedge (the sync engine seam's known cost). A pass that throws
// AFTER incremental_rebuild grew the arena leaves the store unwritten, so a
// LoadedTree arena is now LARGER than the store's rows. The size check must catch
// that and throw, because ranking the store's ids across the extra arena slots
// would silently address nodes the oracle never recorded — the pre-fix misread.
// Loosening `stored.size() == arena.size()` to `<` or dropping it would pass this
// test's input while producing exactly that wrong mapping, so the assertion is
// load-bearing rather than a restatement of current behaviour.
void run_oracle_id_space_grown_arena_refused() {
    const TempDb db;
    store::SqliteTreeStore sql_store(db.path);
    FakeEmbedder emb(2);
    emb.overrides["ok"] = {0.5F, 0.5F};
    FakeLLM llm({"ok", "ok", "ok", "ok"});
    const core::Calibration cal{1.0F, 1.0F};
    maintain::MaintainOptions opts;
    opts.resolution = 1.0F;
    opts.k_neighbors = 4;
    opts.max_concurrency = 1;
    opts.faithfulness_threshold = 60;

    std::vector<maintain::LeafInput> leaves;
    for (int i = 0; i < 8; ++i) {
        leaves.push_back(maintain::LeafInput{"fact " + std::to_string(i)});
    }
    maintain::BuildOptions bopts;
    bopts.resolution = 1.0F;
    bopts.k_neighbors = 4;
    bopts.max_concurrency = 1;
    maintain::BuildResult built = maintain::build_tree(leaves, emb, llm, sql_store, bopts);
    core::Tree arena = std::move(built.tree);
    const std::size_t stored_rows = sql_store.load_tree().size();
    CHECK(stored_rows == arena.size(),
          "precondition: a freshly built and saved arena matches the store", "wedge-pre");

    // Simulate a pass that mutated the arena without persisting: grow it exactly
    // as incremental_rebuild would (append-only), leaving the store behind. A
    // child is attached so the extra node is reachable and the DP stays valid.
    core::Node extra;
    extra.text = "unpersisted summary";
    extra.is_leaf = false;
    extra.own_embedding = make_emb({0.5F, 0.5F});
    extra.child_ids = {arena.root()};
    const core::NodeId grown_root = arena.add_node(std::move(extra));
    arena.set_root(grown_root);
    core::compute_fidelity_loss(arena, 2);
    CHECK(arena.size() > stored_rows, "the unpersisted grow must leave the arena larger",
          "wedge-grow");

    // The truthful space for this arena is still LoadedTree (nothing was written),
    // and its row count no longer matches: the load must refuse rather than rank.
    bool threw = false;
    std::string message;
    try {
        (void)sql_store.load_hierarchy_state(arena, store::OracleIdSpace::LoadedTree);
    } catch (const std::runtime_error &e) {
        threw = true;
        message = e.what();
    }
    CHECK(threw, "a LoadedTree claim over an arena larger than the store must throw",
          "wedge-throws");
    CHECK(message.find("SavedArena") != std::string::npos,
          "the refusal must point the caller at the correct space", "wedge-message");

    // Identical row count but a different arena would NOT be caught (the check is
    // positional, not content-based): assert that documented limit so a later
    // reader does not mistake this guard for a provenance proof.
    core::Tree dense_loaded = sql_store.load_tree();
    CHECK(dense_loaded.size() == stored_rows, "the load_tree image matches the row count",
          "wedge-doc");
    bool same_size_accepted = true;
    try {
        (void)sql_store.load_hierarchy_state(dense_loaded, store::OracleIdSpace::LoadedTree);
    } catch (const std::exception &) {
        same_size_accepted = false;
    }
    CHECK(same_size_accepted,
          "documented limit: a same-size arena passes LoadedTree (shape check, not identity)",
          "wedge-limit");
}

}  // namespace

int main() {
    run_maintenance_pass_via_sqlite_hierarchy();
    run_per_node_error_isolation();
    run_burst_coalescing();
    run_corruption_propagates();
    run_maintenance_pass_healthy_tree_untouched();
    run_identical_children_reuse_not_resummarized();
    run_oracle_id_space_saved_arena();
    run_oracle_id_space_loaded_tree();
    run_oracle_id_space_grown_arena_refused();

    if (g_failures == 0) {
        std::printf("setr-maintain-maintenance-pass-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-maintenance-pass-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
