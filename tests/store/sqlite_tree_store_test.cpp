// SqliteTreeStore round-trip tests (slice 2).
//
// Zero-dependency assert harness (mirrors tests/core/main.cpp): CHECK macro +
// main returning failure. Uses a REAL temp file (not :memory:) so on-disk
// serialization is genuinely exercised, and includes a durability round-trip
// across a fresh connection (close + reopen the same db path).

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace core = setr::core;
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

// A unique temp db path under the system temp dir; removed on destruction.
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_store_test_" +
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

// Builds a non-trivial multi-level tree: root -> [A, B]; A -> [a1, a2];
// B -> [b1, b2]. Nodes carry distinct texts, leaf flags, fidelity vectors, loss,
// subtree_depth (matching the shape: leaves 0, A/B 1, root 2), and a per-node
// own_embedding (the node's own embedding, design decision (B)).
core::Tree make_tree() {
    core::Tree t;

    core::Node root;
    root.text = "root summary";
    root.is_leaf = false;
    root.fidelity = {0.10F, 0.20F, 0.30F, 0.40F};
    root.loss = 0.90F;
    root.subtree_depth = 2;  // root -> A/B -> leaves
    root.own_embedding = make_emb({0.010F, 0.011F, 0.012F, 0.013F});
    t.add_node(std::move(root));  // id 0

    core::Node a;
    a.text = "A summary";
    a.is_leaf = false;
    a.fidelity = {0.11F, 0.21F, 0.31F, 0.41F};
    a.loss = 0.80F;
    a.subtree_depth = 1;  // A -> leaves
    a.own_embedding = make_emb({0.110F, 0.111F, 0.112F, 0.113F});
    t.add_node(std::move(a));  // id 1

    core::Node a1;
    a1.text = "a1 fact";
    a1.is_leaf = true;
    a1.fidelity = {1.00F, 0.00F, 0.00F, 0.00F};
    a1.loss = 0.01F;
    a1.subtree_depth = 0;  // leaf
    a1.own_embedding = make_emb({0.210F, 0.211F, 0.212F, 0.213F});
    t.add_node(std::move(a1));  // id 2

    core::Node a2;
    a2.text = "a2 fact";
    a2.is_leaf = true;
    a2.fidelity = {0.00F, 1.00F, 0.00F, 0.00F};
    a2.loss = 0.02F;
    a2.subtree_depth = 0;  // leaf
    a2.own_embedding = make_emb({0.310F, 0.311F, 0.312F, 0.313F});
    t.add_node(std::move(a2));  // id 3

    core::Node b;
    b.text = "B summary";
    b.is_leaf = false;
    b.fidelity = {0.12F, 0.22F, 0.32F, 0.42F};
    b.loss = 0.70F;
    b.subtree_depth = 1;  // B -> leaves
    b.own_embedding = make_emb({0.410F, 0.411F, 0.412F, 0.413F});
    t.add_node(std::move(b));  // id 4

    core::Node b1;
    b1.text = "b1 fact";
    b1.is_leaf = true;
    b1.fidelity = {0.50F, 0.51F, 0.52F, 0.53F};  // deliberately non-trivial values
    b1.loss = 0.03F;
    b1.subtree_depth = 0;  // leaf
    b1.own_embedding = make_emb({0.510F, 0.511F, 0.512F, 0.513F});
    t.add_node(std::move(b1));  // id 5

    core::Node b2;
    b2.text = "b2 fact";
    b2.is_leaf = true;
    b2.fidelity = {0.60F, 0.61F, 0.62F, 0.63F};
    b2.loss = 0.04F;
    b2.subtree_depth = 0;  // leaf
    b2.own_embedding = make_emb({0.610F, 0.611F, 0.612F, 0.613F});
    t.add_node(std::move(b2));  // id 6

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6};

    t.set_root(0);
    return t;
}

// Number of nodes in the flat arena (Tree::size(), the dense count 0..N-1).
std::size_t node_count(const core::Tree &t) {
    return t.size();
}

bool floats_approx(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) <= 1e-5)) {
            return false;
        }
    }
    return true;
}

bool embeddings_approx(const core::Embedding &a, const core::Embedding &b) {
    return floats_approx(a.values, b.values);
}

bool nodes_equal(const core::Tree &x, const core::Tree &y) {
    if (node_count(x) != node_count(y)) {
        return false;
    }
    if (x.root() != y.root()) {
        return false;
    }
    const std::size_t n = node_count(x);
    for (std::size_t i = 0; i < n; ++i) {
        const core::Node &a = x.node(static_cast<core::NodeId>(i));
        const core::Node &b = y.node(static_cast<core::NodeId>(i));
        if (a.text != b.text || a.is_leaf != b.is_leaf || a.loss != b.loss) {
            return false;
        }
        if (a.subtree_depth != b.subtree_depth) {
            return false;
        }
        if (!floats_approx(a.fidelity, b.fidelity)) {
            return false;
        }
        if (a.child_ids != b.child_ids) {
            return false;
        }
        if (!embeddings_approx(a.own_embedding, b.own_embedding)) {
            return false;
        }
    }
    return true;
}

void run_round_trip_same_connection() {
    const TempDb db;
    store::SqliteTreeStore store(db.path);
    const core::Tree original = make_tree();

    store.save_tree(original);
    const core::Tree loaded = store.load_tree();
    CHECK(node_count(loaded) == 7, "loaded tree must contain all 7 nodes", "round-trip");
    CHECK(nodes_equal(original, loaded), "loaded tree must equal the saved tree", "round-trip");
    // subtree_depth must survive save/load per node (root 2, A/B 1, leaves 0).
    CHECK(loaded.node(0).subtree_depth == 2 && loaded.node(1).subtree_depth == 1 &&
              loaded.node(4).subtree_depth == 1 && loaded.node(2).subtree_depth == 0 &&
              loaded.node(5).subtree_depth == 0,
          "subtree_depth must round-trip per node", "round-trip");
}

// A gapped-arena round-trip: the reachable nodes carry NON-DENSE ids (dead
// nodes sit in the arena between them — the shape a component rebuild leaves
// behind). save_tree persists only the nodes reachable from the root, so the
// stored ids have gaps; the reload must remap them to dense arena ids and
// translate every edge and the root through the same map. Before the remap fix
// this reload threw std::out_of_range (raw stored ids hit Tree::node).
void run_gapped_arena_round_trip() {
    const TempDb db;
    store::SqliteTreeStore store(db.path);

    core::Tree t;
    // Dead nodes 0..2: in the arena, never reachable from the root.
    for (int i = 0; i < 3; ++i) {
        core::Node dead;
        dead.text = "dead" + std::to_string(i);
        dead.is_leaf = true;
        t.add_node(std::move(dead));
    }
    // Live subtree: root 3 -> [4, 5]; 4 -> [6, 7]. Stored ids are non-dense.
    core::Node root;
    root.text = "root summary";
    root.is_leaf = false;
    root.own_embedding = make_emb({0.5F, 0.5F});
    const core::NodeId r = t.add_node(std::move(root));  // id 3
    core::Node a;
    a.text = "A summary";
    a.is_leaf = false;
    a.own_embedding = make_emb({0.4F, 0.4F});
    const core::NodeId a_id = t.add_node(std::move(a));  // id 4
    core::Node b;
    b.text = "B summary";
    b.is_leaf = false;
    b.own_embedding = make_emb({0.6F, 0.6F});
    const core::NodeId b_id = t.add_node(std::move(b));  // id 5
    core::Node l1;
    l1.text = "l1 fact";
    l1.is_leaf = true;
    l1.own_embedding = make_emb({0.1F, 0.0F});
    const core::NodeId l1_id = t.add_node(std::move(l1));  // id 6
    core::Node l2;
    l2.text = "l2 fact";
    l2.is_leaf = true;
    l2.own_embedding = make_emb({0.0F, 0.1F});
    const core::NodeId l2_id = t.add_node(std::move(l2));  // id 7
    t.node(r).child_ids = {a_id, b_id};
    t.node(a_id).child_ids = {l1_id, l2_id};
    t.set_root(r);

    CHECK(t.size() == 8, "precondition: 8 nodes in the arena (3 dead + 5 live)", "gapped arena");

    store.save_tree(t);  // persists only the reachable nodes (stored ids 3..7)
    const core::Tree loaded = store.load_tree();
    CHECK(loaded.size() == 5, "the loaded tree holds only the reachable nodes", "gapped arena");
    // The remap must land the tree on dense ids: root 0, A 1, B 2, l1 3, l2 4.
    CHECK(loaded.root() == 0 && loaded.node(0).text == "root summary",
          "the root row must remap to the new root id", "gapped arena");
    CHECK(loaded.node(0).child_ids == (std::vector<core::NodeId>{1, 2}),
          "edges must remap to the new ids", "gapped arena");
    CHECK(loaded.node(1).child_ids == (std::vector<core::NodeId>{3, 4}),
          "edges must remap to the new ids", "gapped arena");
    CHECK(loaded.node(3).text == "l1 fact" && loaded.node(4).text == "l2 fact",
          "ascending stored-id order must be preserved", "gapped arena");
}

void run_calibration_round_trip() {
    const TempDb db;
    store::SqliteTreeStore store(db.path);

    // Defaults before any save.
    {
        const float loss = store.load_calibration_baselines();
        CHECK(loss == 1.0F, "no baselines stored -> defaults (1.0, 1.0) without throwing",
              "calibration");
    }

    store.save_calibration_baselines(0.75F);
    {
        const float loss = store.load_calibration_baselines();
        CHECK(loss == 0.75F, "saved baselines must load back", "calibration");
    }

    // Overwrite (UPSERT) semantics.
    store.save_calibration_baselines(0.50F);
    {
        const float loss = store.load_calibration_baselines();
        CHECK(loss == 0.50F, "UPSERT must overwrite prior baselines", "calibration");
    }
}

void run_durability_across_connection() {
    const TempDb db;

    // Write with one connection, then close it.
    {
        store::SqliteTreeStore writer(db.path);
        writer.save_tree(make_tree());
        writer.save_calibration_baselines(0.60F);
    }

    // Reopen the same file with a fresh connection and read it back.
    store::SqliteTreeStore reader(db.path);
    const core::Tree loaded = reader.load_tree();
    CHECK(nodes_equal(make_tree(), loaded), "durable tree must survive a fresh connection",
          "durability");
    const float loss = reader.load_calibration_baselines();
    CHECK(loss == 0.60F, "baselines must survive a fresh connection", "durability");
}

void run_empty_throws() {
    // A brand-new, never-saved db has no nodes -> load_tree throws.
    {
        const TempDb db;
        store::SqliteTreeStore store(db.path);
        bool threw = false;
        try {
            (void)store.load_tree();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw, "load_tree on a never-saved db must throw runtime_error", "empty");
    }

    // Saving an empty tree, then loading, must also throw.
    {
        const TempDb db;
        store::SqliteTreeStore store(db.path);
        const core::Tree empty;
        store.save_tree(empty);  // persists an empty set; allowed
        bool threw = false;
        try {
            (void)store.load_tree();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw, "load_tree after saving an empty tree must throw runtime_error", "empty");
    }
}

void run_embedding_integrity() {
    const std::array<float, 4> kGolden{0.1234567F, -0.7654321F, 3.14159265F, 2.7182818F};
    const TempDb db;
    store::SqliteTreeStore store(db.path);

    core::Tree t;
    core::Node n;
    n.text = "embedding carrier";
    n.is_leaf = true;
    n.fidelity = std::vector<float>(kGolden.begin(), kGolden.end());
    n.own_embedding = make_emb(std::vector<float>(kGolden.begin(), kGolden.end()));
    t.add_node(std::move(n));  // id 0
    t.set_root(0);

    store.save_tree(t);
    const core::Tree loaded = store.load_tree();
    CHECK(
        floats_approx(loaded.node(0).fidelity, std::vector<float>(kGolden.begin(), kGolden.end())),
        "fidelity vector must round-trip bit-consistently (float tolerance)",
        "embedding integrity");
    CHECK(embeddings_approx(loaded.node(0).own_embedding, t.node(0).own_embedding),
          "own_embedding must round-trip bit-consistently (float tolerance)",
          "embedding integrity");
}

void run_read_only_open() {
    // (a) A read-only open of a path that does not exist throws runtime_error
    // and must NOT create the database file.
    {
        const TempDb db;
        bool threw = false;
        try {
            store::SqliteTreeStore store(db.path, /*read_only=*/true);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw, "read-only open of a nonexistent path must throw runtime_error",
              "read-only open");
        CHECK(!std::filesystem::exists(db.path), "read-only open must not create the database file",
              "read-only open");
    }

    // (b) A read-only store on an existing file loads the tree and the
    // calibration baselines with identical values.
    {
        const TempDb db;
        store::SqliteTreeStore writer(db.path);
        writer.save_tree(make_tree());
        writer.save_calibration_baselines(0.60F);

        store::SqliteTreeStore reader(db.path, /*read_only=*/true);
        const core::Tree loaded = reader.load_tree();
        CHECK(nodes_equal(make_tree(), loaded),
              "read-only store must load the saved tree identically", "read-only open");
        const float loss = reader.load_calibration_baselines();
        CHECK(loss == 0.60F, "read-only store must load baselines identically", "read-only open");
    }

    // (c) save_tree on a read-only store throws runtime_error.
    {
        const TempDb db;
        store::SqliteTreeStore writer(db.path);
        writer.save_tree(make_tree());

        store::SqliteTreeStore reader(db.path, /*read_only=*/true);
        bool threw = false;
        try {
            reader.save_tree(make_tree());
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw, "save_tree on a read-only store must throw runtime_error", "read-only open");
    }
}

void run_close_reopen_round_trip() {
    // close() + reopen() on the SAME connection: the saved tree and baselines
    // must survive intact.
    const TempDb db;
    store::SqliteTreeStore store(db.path);
    store.save_tree(make_tree());
    store.save_calibration_baselines(0.30F);

    store.close();
    CHECK(store.db_path() == db.path && !store.read_only(),
          "db_path/read_only must still be queryable after close", "close/reopen");

    store.reopen();
    CHECK(nodes_equal(make_tree(), store.load_tree()),
          "the saved tree must round-trip across close()/reopen()", "close/reopen");
    const float loss = store.load_calibration_baselines();
    CHECK(loss == 0.30F, "calibration baselines must survive close()/reopen()", "close/reopen");
}

void run_reopen_after_delete() {
    // Deleting the db file between close and reopen yields a FRESH empty store:
    // reopen() recreates the file and schema, so load_tree throws the
    // empty-store message until something is saved.
    const TempDb db;
    store::SqliteTreeStore store(db.path);
    store.save_tree(make_tree());
    store.close();

    std::error_code remove_ec;
    CHECK(std::filesystem::remove(db.path, remove_ec) && !remove_ec,
          "precondition: the db file must be removable", "reopen delete");
    store.reopen();
    bool threw = false;
    std::string message;
    try {
        (void)store.load_tree();
    } catch (const std::runtime_error &ex) {
        threw = true;
        message = ex.what();
    }
    CHECK(threw, "reopen after delete must produce an empty store (load_tree throws)",
          "reopen delete");
    CHECK(message == "SqliteTreeStore::load_tree: store holds no nodes (empty or never saved)",
          "the throw must carry the store's exact pinned empty-store message", "reopen delete");

    // The reopened store is fully writable: save a new tree, close, reopen, load.
    core::Tree fresh;
    core::Node n;
    n.text = "post-delete tree";
    n.is_leaf = false;
    n.own_embedding = make_emb({0.25F, 0.25F});
    fresh.add_node(std::move(n));  // id 0
    fresh.set_root(0);
    store.save_tree(fresh);
    store.close();
    store.reopen();
    const core::Tree loaded = store.load_tree();
    CHECK(node_count(loaded) == 1 && loaded.node(0).text == "post-delete tree",
          "the reopened store must accept and serve a new tree", "reopen delete");
}

void run_double_close_noop() {
    // A second close() is a documented no-op; the store stays usable.
    const TempDb db;
    store::SqliteTreeStore store(db.path);
    store.save_tree(make_tree());

    store.close();
    store.close();  // must be a no-op

    CHECK(store.db_path() == db.path && !store.read_only(),
          "db_path/read_only must still be queryable after a double close", "double close");
    store.reopen();
    CHECK(node_count(store.load_tree()) == 7, "the store must work normally after a double close",
          "double close");
}

void run_read_only_preserved_across_reopen() {
    // reopen() retains the ctor's mode: a read-only store stays read-only.
    const TempDb db;
    {
        store::SqliteTreeStore writer(db.path);
        writer.save_tree(make_tree());
    }
    store::SqliteTreeStore store(db.path, /*read_only=*/true);
    CHECK(store.read_only(), "precondition: the store must open read-only", "read-only reopen");

    store.close();
    store.reopen();
    CHECK(store.read_only(), "read-only mode must survive close()/reopen()", "read-only reopen");
    CHECK(node_count(store.load_tree()) == 7,
          "the reopened read-only store must still load the tree", "read-only reopen");
}

void run_journal_mode_delete() {
    // The default journal mode is the rollback journal ("delete"): committed
    // data always lives in the main db file, which is what the reset tool's
    // copy-while-open archive step assumes.
    const TempDb db;
    store::SqliteTreeStore store(db.path);
    CHECK(store.journal_mode() == "delete",
          "the default journal mode must be 'delete' (rollback journal)", "journal mode");
}

}  // namespace

int main() {
    run_round_trip_same_connection();
    run_gapped_arena_round_trip();
    run_calibration_round_trip();
    run_durability_across_connection();
    run_empty_throws();
    run_embedding_integrity();
    run_read_only_open();
    run_close_reopen_round_trip();
    run_reopen_after_delete();
    run_double_close_noop();
    run_read_only_preserved_across_reopen();
    run_journal_mode_delete();

    if (g_failures == 0) {
        std::printf("setr-store-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-store-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
