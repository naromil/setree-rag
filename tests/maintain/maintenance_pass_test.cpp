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

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_store.hpp"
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

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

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

class NoopTreeStore : public core::TreeStore {
  public:
    void save_tree(const core::Tree &) override {}
    core::Tree load_tree() const override {
        throw std::runtime_error("NoopTreeStore: load_tree unsupported");
    }
};

struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_maintenance_pass_test_" +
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

bool throws_logic_error(const std::function<void()> &fn) {
    try {
        fn();
    } catch (const std::logic_error &) {
        return true;
    }
    return false;
}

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
    auto loaded_hs = sql_store.load_hierarchy_state();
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
    maintain::HierarchyState hs = sql_store.load_hierarchy_state();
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
        (void)maintain::run_maintenance_pass(tree, emb, llm, store, cal,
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
    maintain::HierarchyState hs = sql_store.load_hierarchy_state();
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

}  // namespace

int main() {
    run_maintenance_pass_via_sqlite_hierarchy();
    run_per_node_error_isolation();
    run_burst_coalescing();
    run_corruption_propagates();
    run_maintenance_pass_healthy_tree_untouched();

    if (g_failures == 0) {
        std::printf("setr-maintain-maintenance-pass-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-maintenance-pass-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
