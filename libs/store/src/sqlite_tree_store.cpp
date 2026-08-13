#include "setr/store/sqlite_tree_store.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "setr/core/tree_node.hpp"

namespace setr::store {

namespace {

using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

constexpr std::size_t kU64Bytes = 8;
constexpr std::size_t kF32Bytes = 4;

// ---------------------------------------------------------------------------
// Fail-fast helpers: every SQLite call goes through these so a failure surfaces
// as a descriptive std::runtime_error instead of a silently ignored return code.
// ---------------------------------------------------------------------------
[[noreturn]] void throw_sqlite(const char *what, sqlite3 *db) {
    throw std::runtime_error(std::string("SqliteTreeStore: ") + what + ": " +
                             (db != nullptr ? sqlite3_errmsg(db) : "unknown error"));
}

// RAII guard for a prepared statement; always finalized, even on early throw.
class Prepared {
  public:
    Prepared(sqlite3 *db, const char *sql, const char *what) : db_(db) {
        const int rc = sqlite3_prepare_v2(db, sql, -1, &stmt_, nullptr);
        if (rc != SQLITE_OK) {
            if (stmt_ != nullptr) {
                sqlite3_finalize(stmt_);
                stmt_ = nullptr;
            }
            throw_sqlite(what, db_);
        }
    }
    ~Prepared() {
        if (stmt_ != nullptr) {
            sqlite3_finalize(stmt_);
        }
    }
    Prepared(const Prepared &) = delete;
    Prepared &operator=(const Prepared &) = delete;
    sqlite3_stmt *get() const { return stmt_; }

  private:
    sqlite3 *db_;
    sqlite3_stmt *stmt_{nullptr};
};

void bind_int64(sqlite3_stmt *stmt, int idx, std::int64_t v, const char *what, sqlite3 *db) {
    if (sqlite3_bind_int64(stmt, idx, v) != SQLITE_OK) {
        throw_sqlite(what, db);
    }
}

void bind_double(sqlite3_stmt *stmt, int idx, double v, const char *what, sqlite3 *db) {
    if (sqlite3_bind_double(stmt, idx, v) != SQLITE_OK) {
        throw_sqlite(what, db);
    }
}

void bind_text(sqlite3_stmt *stmt, int idx, const std::string &v, const char *what, sqlite3 *db) {
    const int len = static_cast<int>(v.size());
    if (sqlite3_bind_text(stmt, idx, v.data(), len, SQLITE_TRANSIENT) != SQLITE_OK) {
        throw_sqlite(what, db);
    }
}

void bind_blob(sqlite3_stmt *stmt, int idx, const std::vector<std::byte> &v, const char *what,
               sqlite3 *db) {
    const int len = static_cast<int>(v.size());
    if (sqlite3_bind_blob(stmt, idx, v.data(), len, SQLITE_TRANSIENT) != SQLITE_OK) {
        throw_sqlite(what, db);
    }
}

// Steps a statement that must land on one row (SELECT). Throws otherwise.
void step_to_row(sqlite3_stmt *stmt, const char *what, sqlite3 *db) {
    const int rc = sqlite3_step(stmt);
    if (rc != SQLITE_ROW) {
        throw_sqlite(what, db);
    }
}

// Steps a statement that must land on DONE (an INSERT/UPDATE/DELETE). Throws otherwise.
// Also resets the statement so a reused prepared INSERT can be re-bound for the next row.
void step_to_done(sqlite3_stmt *stmt, const char *what, sqlite3 *db) {
    const int rc = sqlite3_step(stmt);
    if (rc != SQLITE_DONE) {
        throw_sqlite(what, db);
    }
    if (sqlite3_reset(stmt) != SQLITE_OK) {
        throw_sqlite(what, db);
    }
}

// ---------------------------------------------------------------------------
// Binary serialization — a stable little-endian format shared by save/load:
//   * std::vector<float> -> u64 LE count, then that many 4-byte LE IEEE-754 floats.
//   * own_embedding      -> a single embedding, serialized exactly as the
//                           std::vector<float> above (no per-embedding count).
// ---------------------------------------------------------------------------
void append_u64(std::vector<std::byte> &out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::byte>(v & 0xFFu));
        v >>= 8;
    }
}

void append_f32(std::vector<std::byte> &out, float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::byte>(bits & 0xFFu));
        bits >>= 8;
    }
}

void append_floats(std::vector<std::byte> &out, const std::vector<float> &floats) {
    append_u64(out, static_cast<std::uint64_t>(floats.size()));
    for (const float f : floats) {
        append_f32(out, f);
    }
}

std::vector<std::byte> serialize_floats(const std::vector<float> &floats) {
    std::vector<std::byte> out;
    append_floats(out, floats);
    return out;
}

// Little-endian scalar readers. `p` points at the LSB-first bytes.
std::uint64_t read_u64(const std::byte *p) {
    std::uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8) | static_cast<std::uint64_t>(static_cast<std::uint8_t>(p[i]));
    }
    return v;
}

float read_f32(const std::byte *p) {
    std::uint32_t bits = 0;
    for (int i = 3; i >= 0; --i) {
        bits = (bits << 8) | static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[i]));
    }
    float f = 0.0F;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Bounds-checked cursor over a blob; every unterminated/invalid field fails fast.
class BlobReader {
  public:
    BlobReader(const void *data, std::size_t len, const char *what)
        : data_(static_cast<const std::byte *>(data)), len_(len), what_(what) {}

    std::uint64_t take_u64() {
        require(kU64Bytes);
        const std::uint64_t v = read_u64(data_ + pos_);
        pos_ += kU64Bytes;
        return v;
    }

    float take_f32() {
        require(kF32Bytes);
        const float v = read_f32(data_ + pos_);
        pos_ += kF32Bytes;
        return v;
    }

    std::vector<float> take_floats() {
        const std::uint64_t count = take_u64();
        if (count > len_) {
            fail("implausible float count");
        }
        std::vector<float> floats;
        floats.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t i = 0; i < count; ++i) {
            floats.push_back(take_f32());
        }
        return floats;
    }

  private:
    [[noreturn]] void fail(const char *reason) const {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what_ + ": " + reason);
    }

    void require(std::size_t n) {
        if (pos_ > len_ || n > len_ - pos_) {
            fail("truncated blob");
        }
    }

    const std::byte *data_;
    std::size_t len_;
    std::size_t pos_{0};
    const char *what_;
};

// ---------------------------------------------------------------------------
// Tree enumeration. The flat Tree arena assigns every node a contiguous index
// 0..N-1 (add_node assigns the next arena index), but Tree exposes no size()/node
// iteration API, so a well-formed tree is enumerated by a DFS that starts at
// root() and follows children(), visiting each node exactly once.
// ---------------------------------------------------------------------------
std::vector<NodeId> collect_all_ids(const Tree &tree) {
    std::vector<NodeId> ids;
    std::unordered_set<NodeId> visited;
    std::function<void(NodeId)> visit = [&](NodeId id) {
        if (!visited.insert(id).second) {
            return;
        }
        ids.push_back(id);
        for (const NodeId child : tree.children(id)) {
            visit(child);
        }
    };
    visit(tree.root());
    return ids;
}

}  // namespace

// ---------------------------------------------------------------------------
// SqliteTreeStore
// ---------------------------------------------------------------------------
SqliteTreeStore::SqliteTreeStore(const std::filesystem::path &db_path, bool read_only)
    : db_path_(db_path), read_only_(read_only) {
    open_db();
}

void SqliteTreeStore::open_db() {
    // Read-only opens use SQLITE_OPEN_READONLY (never creates the file) and skip
    // the schema DDL; read-write opens create the file if needed and run the
    // CREATE TABLE IF NOT EXISTS schema. `read_only_` is retained so a store
    // reopened via reopen() stays in the ctor's mode.
    const int rc = read_only_
                       ? sqlite3_open_v2(db_path_.c_str(), &db_, SQLITE_OPEN_READONLY, nullptr)
                       : sqlite3_open(db_path_.c_str(), &db_);
    if (rc != SQLITE_OK) {
        std::string msg = db_ != nullptr ? sqlite3_errmsg(db_) : "failed to open database";
        if (db_ != nullptr) {
            sqlite3_close(db_);
            db_ = nullptr;
        }
        throw std::runtime_error("SqliteTreeStore: cannot open '" + db_path_.string() +
                                 "': " + msg);
    }
    if (!read_only_) {
        try {
            create_schema();
        } catch (...) {
            close();
            throw;
        }
    }
}

SqliteTreeStore::~SqliteTreeStore() {
    close();
}

void SqliteTreeStore::close() {
    if (db_ != nullptr) {
        sqlite3_close_v2(db_);
        db_ = nullptr;
    }
}

void SqliteTreeStore::reopen() {
    close();
    open_db();
}

std::string SqliteTreeStore::journal_mode() const {
    Prepared st(db_, "PRAGMA journal_mode;", "query journal_mode");
    step_to_row(st.get(), "query journal_mode", db_);
    const auto *mode = sqlite3_column_text(st.get(), 0);
    return mode != nullptr ? std::string(reinterpret_cast<const char *>(mode)) : std::string();
}

void SqliteTreeStore::exec(const char *sql, const char *what) const {
    char *errmsg = nullptr;
    const int rc = sqlite3_exec(db_, sql, nullptr, nullptr, &errmsg);
    if (rc != SQLITE_OK) {
        const std::string detail = errmsg != nullptr ? errmsg : sqlite3_errmsg(db_);
        if (errmsg != nullptr) {
            sqlite3_free(errmsg);
        }
        throw std::runtime_error(std::string("SqliteTreeStore: ") + what + ": " + detail);
    }
}

void SqliteTreeStore::create_schema() {
    const char *schema =
        "CREATE TABLE IF NOT EXISTS nodes("
        "  id INTEGER PRIMARY KEY,"
        "  text TEXT NOT NULL,"
        "  is_leaf INTEGER NOT NULL,"
        "  fidelity BLOB NOT NULL,"
        "  loss REAL NOT NULL,"
        "  subtree_depth INTEGER NOT NULL,"
        "  own_embedding BLOB NOT NULL);"
        "CREATE TABLE IF NOT EXISTS edges("
        "  parent_id INTEGER NOT NULL,"
        "  child_id INTEGER NOT NULL,"
        "  child_order INTEGER NOT NULL,"
        "  PRIMARY KEY(parent_id, child_id));"
        "CREATE TABLE IF NOT EXISTS root(node_id INTEGER NOT NULL);"
        "CREATE TABLE IF NOT EXISTS calibration(key TEXT PRIMARY KEY, value REAL NOT NULL);";
    exec(schema, "create schema");
}

void SqliteTreeStore::save_tree(const Tree &tree) {
    exec("BEGIN", "begin save_tree transaction");
    try {
        exec("DELETE FROM nodes", "clear nodes");
        exec("DELETE FROM edges", "clear edges");
        exec("DELETE FROM root", "clear root");

        // An empty tree persists an empty set (no nodes/edges/root rows). The DFS
        // below cannot run on an empty arena because there is no root to visit.
        if (!tree.empty()) {
            std::vector<NodeId> ids = collect_all_ids(tree);
            const char *insert_node =
                "INSERT INTO nodes(id, text, is_leaf, fidelity, loss, subtree_depth, "
                "own_embedding) "
                "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)";
            const char *insert_edge =
                "INSERT INTO edges(parent_id, child_id, child_order) VALUES(?1, ?2, ?3)";
            const char *insert_root = "INSERT INTO root(node_id) VALUES(?1)";

            Prepared st_node(db_, insert_node, "insert node");
            Prepared st_edge(db_, insert_edge, "insert edge");
            Prepared st_root(db_, insert_root, "insert root");

            for (const NodeId id : ids) {
                const Node &n = tree.node(id);
                const std::vector<std::byte> fidelity = serialize_floats(n.fidelity);
                const std::vector<std::byte> own = serialize_floats(n.own_embedding.values);

                bind_int64(st_node.get(), 1, static_cast<std::int64_t>(id), "bind node id", db_);
                bind_text(st_node.get(), 2, n.text, "bind node text", db_);
                bind_int64(st_node.get(), 3, n.is_leaf ? 1 : 0, "bind node leaf", db_);
                bind_blob(st_node.get(), 4, fidelity, "bind node fidelity", db_);
                bind_double(st_node.get(), 5, static_cast<double>(n.loss), "bind node loss", db_);
                bind_int64(st_node.get(), 6, static_cast<std::int64_t>(n.subtree_depth),
                           "bind node subtree_depth", db_);
                bind_blob(st_node.get(), 7, own, "bind node own_embedding", db_);
                step_to_done(st_node.get(), "insert node", db_);

                const std::vector<NodeId> child_ids = tree.children(id);
                for (std::size_t order = 0; order < child_ids.size(); ++order) {
                    bind_int64(st_edge.get(), 1, static_cast<std::int64_t>(id), "bind edge parent",
                               db_);
                    bind_int64(st_edge.get(), 2, static_cast<std::int64_t>(child_ids[order]),
                               "bind edge child", db_);
                    bind_int64(st_edge.get(), 3, static_cast<std::int64_t>(order),
                               "bind edge order", db_);
                    step_to_done(st_edge.get(), "insert edge", db_);
                }
            }

            bind_int64(st_root.get(), 1, static_cast<std::int64_t>(tree.root()), "bind root", db_);
            step_to_done(st_root.get(), "insert root", db_);
        }

        exec("COMMIT", "commit save_tree transaction");
    } catch (...) {
        exec("ROLLBACK", "rollback save_tree transaction");
        throw;
    }
}

Tree SqliteTreeStore::load_tree() const {
    const char *count_nodes = "SELECT COUNT(*) FROM nodes";
    Prepared st_count(db_, count_nodes, "count nodes");
    step_to_row(st_count.get(), "count nodes", db_);
    const std::int64_t total = sqlite3_column_int64(st_count.get(), 0);
    if (total == 0) {
        throw std::runtime_error(
            "SqliteTreeStore::load_tree: store holds no nodes (empty or never saved)");
    }

    Tree tree;

    const char *select_nodes =
        "SELECT id, text, is_leaf, fidelity, loss, subtree_depth, own_embedding "
        "FROM nodes ORDER BY id";
    Prepared st_nodes(db_, select_nodes, "select nodes");
    while (true) {
        const int rc = sqlite3_step(st_nodes.get());
        if (rc == SQLITE_DONE) {
            break;
        }
        if (rc != SQLITE_ROW) {
            throw_sqlite("select nodes", db_);
        }

        const int col_text = 1;
        const int col_leaf = 2;
        const int col_fidelity = 3;
        const int col_loss = 4;
        const int col_subtree_depth = 5;
        const int col_own = 6;

        Node n;
        // add_node() reassigns id to the arena index, so the stored id is not written
        // here; nodes are read in ascending id order to keep id == arena index.
        const auto *text_ptr = sqlite3_column_text(st_nodes.get(), col_text);
        if (text_ptr == nullptr) {
            n.text.clear();
        } else {
            n.text.assign(reinterpret_cast<const char *>(text_ptr),
                          static_cast<std::size_t>(sqlite3_column_bytes(st_nodes.get(), col_text)));
        }
        n.is_leaf = sqlite3_column_int(st_nodes.get(), col_leaf) != 0;
        n.loss = static_cast<float>(sqlite3_column_double(st_nodes.get(), col_loss));
        n.subtree_depth =
            static_cast<std::uint32_t>(sqlite3_column_int64(st_nodes.get(), col_subtree_depth));

        BlobReader fid_reader(
            sqlite3_column_blob(st_nodes.get(), col_fidelity),
            static_cast<std::size_t>(sqlite3_column_bytes(st_nodes.get(), col_fidelity)),
            "node fidelity blob");
        n.fidelity = fid_reader.take_floats();

        BlobReader own_reader(
            sqlite3_column_blob(st_nodes.get(), col_own),
            static_cast<std::size_t>(sqlite3_column_bytes(st_nodes.get(), col_own)),
            "own_embedding blob");
        n.own_embedding.values = own_reader.take_floats();

        tree.add_node(std::move(n));
    }

    const char *select_edges =
        "SELECT parent_id, child_id FROM edges ORDER BY parent_id, child_order";
    Prepared st_edges(db_, select_edges, "select edges");
    while (true) {
        const int rc = sqlite3_step(st_edges.get());
        if (rc == SQLITE_DONE) {
            break;
        }
        if (rc != SQLITE_ROW) {
            throw_sqlite("select edges", db_);
        }
        const auto parent = static_cast<NodeId>(sqlite3_column_int64(st_edges.get(), 0));
        const auto child = static_cast<NodeId>(sqlite3_column_int64(st_edges.get(), 1));
        tree.node(parent).child_ids.push_back(child);
    }

    const char *select_root = "SELECT node_id FROM root LIMIT 1";
    Prepared st_root(db_, select_root, "select root");
    const int rc = sqlite3_step(st_root.get());
    if (rc == SQLITE_ROW) {
        tree.set_root(static_cast<NodeId>(sqlite3_column_int64(st_root.get(), 0)));
    } else if (rc != SQLITE_DONE) {
        throw_sqlite("select root", db_);
    }

    return tree;
}

void SqliteTreeStore::save_calibration_baselines(float loss_baseline, float fidelity_baseline) {
    exec("BEGIN", "begin save baselines transaction");
    try {
        const char *upsert = "INSERT INTO calibration(key, value) VALUES(?1, ?2) "
                             "ON CONFLICT(key) DO UPDATE SET value = excluded.value";
        Prepared st_upsert(db_, upsert, "upsert baseline");

        bind_text(st_upsert.get(), 1, "loss_baseline", "bind baseline key", db_);
        bind_double(st_upsert.get(), 2, static_cast<double>(loss_baseline), "bind baseline value",
                    db_);
        step_to_done(st_upsert.get(), "upsert loss baseline", db_);

        bind_text(st_upsert.get(), 1, "fidelity_baseline", "bind baseline key", db_);
        bind_double(st_upsert.get(), 2, static_cast<double>(fidelity_baseline),
                    "bind baseline value", db_);
        step_to_done(st_upsert.get(), "upsert fidelity baseline", db_);

        exec("COMMIT", "commit save baselines transaction");
    } catch (...) {
        exec("ROLLBACK", "rollback save baselines transaction");
        throw;
    }
}

std::pair<float, float> SqliteTreeStore::load_calibration_baselines() const {
    constexpr float kDefaultBaseline = 1.0F;

    const char *select = "SELECT value FROM calibration WHERE key = ?1";
    Prepared st_select(db_, select, "select baseline");

    auto read_baseline = [&](const char *key) -> float {
        // Reset first so the statement is clean regardless of the prior step's outcome
        // (a stepped-but-unreset statement rejects a subsequent bind with SQLITE_MISUSE).
        if (sqlite3_reset(st_select.get()) != SQLITE_OK) {
            throw_sqlite("reset baseline statement", db_);
        }
        bind_text(st_select.get(), 1, key, "bind baseline key", db_);
        const int rc = sqlite3_step(st_select.get());
        float result = kDefaultBaseline;
        if (rc == SQLITE_ROW) {
            result = static_cast<float>(sqlite3_column_double(st_select.get(), 0));
        } else if (rc != SQLITE_DONE) {
            throw_sqlite("select baseline", db_);
        }
        return result;
    };

    const float loss_baseline = read_baseline("loss_baseline");
    const float fidelity_baseline = read_baseline("fidelity_baseline");
    return {loss_baseline, fidelity_baseline};
}

}  // namespace setr::store
