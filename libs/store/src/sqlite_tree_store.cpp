#include "setr/store/sqlite_tree_store.hpp"

#include "setr/core/tree_node.hpp"
#include "setr/core/tree_walk.hpp"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace setr::store {

namespace {

using setr::core::collect_all_ids;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;
constexpr std::size_t kU64Bytes = 8;
constexpr std::size_t kU32Bytes = 4;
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

// bind_text/bind_blob use SQLITE_STATIC, not SQLITE_TRANSIENT: every caller keeps
// the bound buffer alive until the statement is finalized — the node/hierarchy
// writers declare their scratch buffers BEFORE the Prepared statements, so the
// statements finalize first, and node text lives in the caller's tree, which
// outlives the statement. SQLite therefore copies nothing at bind time (a
// SQLITE_TRANSIENT bind copies every blob and text a second time).
void bind_text(sqlite3_stmt *stmt, int idx, const std::string &v, const char *what, sqlite3 *db) {
    const int len = static_cast<int>(v.size());
    if (sqlite3_bind_text(stmt, idx, v.data(), len, SQLITE_STATIC) != SQLITE_OK) {
        throw_sqlite(what, db);
    }
}

void bind_blob(sqlite3_stmt *stmt, int idx, const std::vector<std::byte> &v, const char *what,
               sqlite3 *db) {
    const int len = static_cast<int>(v.size());
    if (sqlite3_bind_blob(stmt, idx, v.data(), len, SQLITE_STATIC) != SQLITE_OK) {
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
// Note: sqlite3_reset after SQLITE_DONE returns the last step's code, so a post-DONE
// reset error check can never fire — reset is kept for reuse but not error-checked.
void step_to_done(sqlite3_stmt *stmt, const char *what, sqlite3 *db) {
    const int rc = sqlite3_step(stmt);
    if (rc != SQLITE_DONE) {
        throw_sqlite(what, db);
    }
    (void)sqlite3_reset(stmt);
}

// Best-effort ROLLBACK for the catch blocks of the save transactions. When the
// failure being handled IS a failed COMMIT, SQLite has usually already ended the
// transaction, so ROLLBACK would throw "cannot rollback - no transaction is
// active" — thrown from inside the catch block, that would REPLACE the real
// error with the rollback's. Swallowing the rollback failure keeps the original
// exception as the one the caller sees; the atomicity guarantee is unchanged
// (leaving no transaction open is what matters, and a COMMIT failure already
// left none).
void rollback_quiet(sqlite3 *db) noexcept {
    char *errmsg = nullptr;
    (void)sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, &errmsg);
    if (errmsg != nullptr) {
        sqlite3_free(errmsg);
    }
}

// ---------------------------------------------------------------------------
// Binary serialization — a stable little-endian format shared by save/load:
//   * std::vector<float> -> u64 LE count, then that many 4-byte LE IEEE-754 floats.
//   * own_embedding      -> same as above (one embedding = one vector<float>,
//   *                      with its u64 LE count prefix). The writer (append_*)
//   *                      and reader (BlobReader) are symmetric; round-trip must
//   *                      be bit-identical (see sqlite_tree_store_test).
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
    // Reserve the exact final size up front: a 384-dim embedding blob is 1544
    // bytes, so growing byte-at-a-time would reallocate ~12 times per blob (twice
    // per node) on every replace-all save.
    out.reserve(out.size() + kU64Bytes + floats.size() * kF32Bytes);
    append_u64(out, static_cast<std::uint64_t>(floats.size()));
    for (const float f : floats) {
        append_f32(out, f);
    }
}
// Little-endian scalar readers. `p` points at the LSB-first bytes.
std::uint64_t read_u64(const std::byte *p) {
    std::uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8) | static_cast<std::uint64_t>(static_cast<std::uint8_t>(p[i]));
    }
    return v;
}

std::uint32_t read_u32(const std::byte *p) {
    std::uint32_t v = 0;
    for (int i = 3; i >= 0; --i) {
        v = (v << 8) | static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[i]));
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

void append_u32(std::vector<std::byte> &out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::byte>(v & 0xFFu));
        v >>= 8;
    }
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

    std::uint32_t take_u32() {
        require(kU32Bytes);
        const std::uint32_t v = read_u32(data_ + pos_);
        pos_ += kU32Bytes;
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
        // The count must fit the REMAINING bytes (4 per float): the previous
        // `count > len_` bound accepted 4x the blob's bytes and let a corrupt
        // blob reserve that much before failing on the first truncated read.
        // take_u64() has already advanced pos_ past the checked count prefix.
        if (count > (len_ - pos_) / kF32Bytes) {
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
// HierarchyState serialization — little-endian, deterministic.
// community_assignment: u64 LE count, then count * u32 LE (community ids).
// knn_adjacency: u64 LE N (vertices), then for each u: u32 LE count, then
//   count * (u32 LE v, f32 LE w) pairs. Both N and per-vertex lists are sorted
// Every serialize_*_into CLEARS `out` and writes the canonical blob into it. The
// caller owns the buffer so it can be reused across rows (no per-row allocation)
// and outlive the statement that binds it (SQLITE_STATIC).
void serialize_community_assignment_into(std::vector<std::byte> &out,
                                         const std::vector<std::size_t> &assignment) {
    out.clear();
    out.reserve(kU64Bytes + assignment.size() * kU32Bytes);
    append_u64(out, static_cast<std::uint64_t>(assignment.size()));
    for (std::size_t c : assignment) {
        if (c > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("SqliteTreeStore: community id exceeds UINT32_MAX");
        }
        assert(c <= std::numeric_limits<std::uint32_t>::max());
        append_u32(out, static_cast<std::uint32_t>(c));
    }
}

void serialize_knn_adjacency_into(
    std::vector<std::byte> &out,
    const std::vector<std::vector<std::pair<std::size_t, float>>> &adj) {
    out.clear();
    // Each vertex costs a u32 degree; each neighbor a u32 + an f32.
    std::size_t neighbor_count = 0;
    for (const auto &list : adj) {
        neighbor_count += list.size();
    }
    out.reserve(kU64Bytes + adj.size() * kU32Bytes + neighbor_count * (kU32Bytes + kF32Bytes));
    append_u64(out, static_cast<std::uint64_t>(adj.size()));
    for (const auto &neighbors : adj) {
        if (neighbors.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("SqliteTreeStore: knn adjacency size exceeds UINT32_MAX");
        }
        append_u32(out, static_cast<std::uint32_t>(neighbors.size()));
        for (const auto &pr : neighbors) {
            if (pr.first > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error("SqliteTreeStore: knn neighbor id exceeds UINT32_MAX");
            }
            assert(pr.first <= std::numeric_limits<std::uint32_t>::max());
            append_u32(out, static_cast<std::uint32_t>(pr.first));
            append_f32(out, pr.second);
        }
    }
}

std::vector<std::size_t> deserialize_community_assignment(const void *data, std::size_t len,
                                                          const char *what) {
    BlobReader r(data, len, what);
    const std::uint64_t count = r.take_u64();
    if (count > (1ULL << 28)) {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                 ": implausible community count");
    }
    if (len >= 8 && count > (len - 8) / 4) {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                 ": implausible community count");
    }
    std::vector<std::size_t> out;
    out.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        out.push_back(static_cast<std::size_t>(r.take_u32()));
    }
    return out;
}

std::vector<std::vector<std::pair<std::size_t, float>>>
deserialize_knn_adjacency(const void *data, std::size_t len, const char *what) {
    BlobReader r(data, len, what);
    const std::uint64_t n = r.take_u64();
    if (n > (1ULL << 28)) {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                 ": implausible knn vertex count");
    }
    if (len >= 8 && n > (len - 8) / 4) {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                 ": implausible knn vertex count");
    }
    std::vector<std::vector<std::pair<std::size_t, float>>> out;
    out.reserve(static_cast<std::size_t>(n));
    for (std::uint64_t u = 0; u < n; ++u) {
        const std::uint32_t cnt = r.take_u32();
        if (cnt > (1U << 28)) {
            throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                     ": implausible knn degree");
        }
        // Each neighbor is 8 bytes (u32 + f32); remaining bytes check via BlobReader will
        // fail on truncated, but pre-check implausible degree vs remaining length.
        std::vector<std::pair<std::size_t, float>> neighbors;
        neighbors.reserve(cnt);
        for (std::uint32_t k = 0; k < cnt; ++k) {
            const std::uint32_t v = r.take_u32();
            const float w = r.take_f32();
            // A neighbour is a VERTEX INDEX of this level, and every consumer
            // indexes per-vertex scratch with it (Leiden's kvc_acc, the
            // community assignment's vertex ids). A blob carrying v >= n would
            // otherwise be stored and index OUT OF BOUNDS on the first pass
            // (writes, not just reads) — reject it here, at the boundary.
            if (static_cast<std::uint64_t>(v) >= n) {
                throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                         ": neighbour vertex " + std::to_string(v) +
                                         " out of range for a graph of " + std::to_string(n) +
                                         " vertices");
            }
            neighbors.emplace_back(static_cast<std::size_t>(v), w);
        }
        out.push_back(std::move(neighbors));
    }
    return out;
}

// Node id lists (member_ids / parent_ids): u64 LE count, then count * u64 LE
// arena node ids. Bounds-checked on read with the same plausibility guards as
// the other blobs.
void serialize_node_ids_into(std::vector<std::byte> &out,
                             const std::vector<setr::core::NodeId> &ids) {
    out.clear();
    out.reserve(kU64Bytes + ids.size() * kU64Bytes);
    append_u64(out, static_cast<std::uint64_t>(ids.size()));
    for (const setr::core::NodeId id : ids) {
        append_u64(out, static_cast<std::uint64_t>(id));
    }
}

std::vector<setr::core::NodeId> deserialize_node_ids(const void *data, std::size_t len,
                                                     const char *what) {
    BlobReader r(data, len, what);
    const std::uint64_t count = r.take_u64();
    if (count > (1ULL << 28)) {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                 ": implausible id count");
    }
    if (len >= 8 && count > (len - 8) / 8) {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                 ": implausible id count");
    }
    std::vector<setr::core::NodeId> out;
    out.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        out.push_back(static_cast<setr::core::NodeId>(r.take_u64()));
    }
    return out;
}

// Member centroids: u64 LE count of embeddings, then per embedding the standard
// own_embedding blob format (u64 LE float count + f32 LE values).
void serialize_member_centroids_into(std::vector<std::byte> &out,
                                     const std::vector<setr::core::Embedding> &cents) {
    out.clear();
    std::size_t values = 0;
    for (const setr::core::Embedding &e : cents) {
        values += e.values.size();
    }
    out.reserve(kU64Bytes + cents.size() * kU64Bytes + values * kF32Bytes);
    append_u64(out, static_cast<std::uint64_t>(cents.size()));
    for (const setr::core::Embedding &e : cents) {
        append_floats(out, e.values);
    }
}

std::vector<setr::core::Embedding> deserialize_member_centroids(const void *data, std::size_t len,
                                                                const char *what) {
    BlobReader r(data, len, what);
    const std::uint64_t count = r.take_u64();
    if (count > (1ULL << 28)) {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                 ": implausible centroid count");
    }
    if (len >= 8 && count > (len - 8) / 8) {
        throw std::runtime_error(std::string("SqliteTreeStore: corrupt ") + what +
                                 ": implausible centroid count");
    }
    std::vector<setr::core::Embedding> out;
    out.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        out.push_back(setr::core::Embedding{r.take_floats()});
    }
    return out;
}

// ---------------------------------------------------------------------------
// On-disk-id -> arena-id translation (ONE definition, shared by load_tree and
// load_hierarchy_state).
//
// save_tree/save_tree_with_hierarchy persist the ARENA ids of the nodes
// reachable from the root, so after an incremental rebuild the stored ids have
// gaps (superseded internals stay unreferenced in the append-only arena). The
// loader rebuilds a dense arena and hands out 0..N-1 in the order it reads the
// rows (SELECT ... ORDER BY id), so the k-th stored id becomes arena id k.
// Every id-bearing table must be translated through the same map: the edges and
// the root row on load, and the hierarchy_state oracle ids (member_ids /
// parent_ids) whose consumer compares them against the live arena's node ids
// (libs/maintain/src/incremental_rebuild.cpp).
std::unordered_map<NodeId, NodeId> dense_remap(const std::vector<NodeId> &stored_ids_ascending) {
    std::unordered_map<NodeId, NodeId> remap;
    remap.reserve(stored_ids_ascending.size());
    for (std::size_t i = 0; i < stored_ids_ascending.size(); ++i) {
        remap.emplace(stored_ids_ascending[i], static_cast<NodeId>(i));
    }
    return remap;
}

// The stored node ids in the order load_tree adds them (ascending stored id).
std::vector<NodeId> stored_node_ids(sqlite3 *db) {
    Prepared st(db, "SELECT id FROM nodes ORDER BY id", "select node ids");
    std::vector<NodeId> ids;
    while (true) {
        const int rc = sqlite3_step(st.get());
        if (rc == SQLITE_DONE) {
            break;
        }
        if (rc != SQLITE_ROW) {
            throw_sqlite("select node ids", db);
        }
        ids.push_back(static_cast<NodeId>(sqlite3_column_int64(st.get(), 0)));
    }
    return ids;
}

}  // namespace

// ---------------------------------------------------------------------------
// SqliteTreeStore
// ---------------------------------------------------------------------------
SqliteTreeStore::SqliteTreeStore(std::filesystem::path db_path, bool read_only)
    : db_path_(std::move(db_path)), read_only_(read_only) {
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
    // The calibration table is retired (ADR-0023): new DBs no longer create it;
    // old DBs may still hold an unread calibration table, which is ignored.
    const char *schema = "CREATE TABLE IF NOT EXISTS nodes("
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
                         "CREATE TABLE IF NOT EXISTS hierarchy_state("
                         "  level INTEGER PRIMARY KEY,"
                         "  community_assignment BLOB NOT NULL,"
                         "  knn_adjacency BLOB NOT NULL,"
                         "  height INTEGER NOT NULL,"
                         "  member_ids BLOB,"
                         "  member_centroids BLOB,"
                         "  parent_ids BLOB,"
                         "  leiden_assignment BLOB);";
    exec(schema, "create schema");
}

void SqliteTreeStore::save_tree(const Tree &tree) {
    // Atomic replacement: BEGIN IMMEDIATE + DELETE nodes/edges/root, then
    // re-insert reachable nodes (write_tree_rows — the ONE node/edge/root
    // writer, shared with save_tree_with_hierarchy). This mirrors
    // save_tree_with_hierarchy's transactional pattern (BEGIN IMMEDIATE for
    // consistency) but intentionally leaves hierarchy_state untouched — it is
    // stale after a plain save_tree. Callers that need atomic tree+hierarchy
    // persistence must use save_tree_with_hierarchy, which replaces
    // nodes/edges/root AND hierarchy_state in a single transaction. All DELETEs
    // are unconditional — create_schema ensures the tables exist (no
    // sqlite_master probe needed). save_tree does not touch hierarchy_state.
    exec("BEGIN IMMEDIATE", "begin save_tree transaction");
    try {
        exec("DELETE FROM nodes", "clear nodes");
        exec("DELETE FROM edges", "clear edges");
        exec("DELETE FROM root", "clear root");
        write_tree_rows(tree);
        exec("COMMIT", "commit save_tree transaction");
    } catch (...) {
        rollback_quiet(db_);
        throw;
    }
}

void SqliteTreeStore::write_tree_rows(const Tree &tree) {
    // An empty tree persists an empty set (no nodes/edges/root rows). The DFS
    // below cannot run on an empty arena because there is no root to visit.
    // DFS-from-root is deliberate: it enumerates only nodes reachable from
    // root(), so a corrupt tree with orphaned nodes never persists them.
    if (tree.empty()) {
        return;
    }

    std::vector<NodeId> ids = collect_all_ids(tree);
    const char *insert_node =
        "INSERT INTO nodes(id, text, is_leaf, fidelity, loss, subtree_depth, own_embedding) "
        "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)";
    const char *insert_edge =
        "INSERT INTO edges(parent_id, child_id, child_order) VALUES(?1, ?2, ?3)";
    const char *insert_root = "INSERT INTO root(node_id) VALUES(?1)";

    // The blob buffers are declared BEFORE the Prepared statements (so the
    // statements finalize first, while the buffers are still alive — the
    // SQLITE_STATIC lifetime contract) and live for the WHOLE loop (cleared and
    // refilled per node) so the node loop allocates no blob buffer per row.
    // `n.text` likewise outlives the statement (the tree is the caller's).
    std::vector<std::byte> fidelity;
    std::vector<std::byte> own;

    Prepared st_node(db_, insert_node, "insert node");
    Prepared st_edge(db_, insert_edge, "insert edge");
    Prepared st_root(db_, insert_root, "insert root");

    for (const NodeId id : ids) {
        const Node &n = tree.node(id);
        fidelity.clear();
        own.clear();
        append_floats(fidelity, n.fidelity);
        append_floats(own, n.own_embedding.values);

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
            bind_int64(st_edge.get(), 1, static_cast<std::int64_t>(id), "bind edge parent", db_);
            bind_int64(st_edge.get(), 2, static_cast<std::int64_t>(child_ids[order]),
                       "bind edge child", db_);
            bind_int64(st_edge.get(), 3, static_cast<std::int64_t>(order), "bind edge order", db_);
            step_to_done(st_edge.get(), "insert edge", db_);
        }
    }

    bind_int64(st_root.get(), 1, static_cast<std::int64_t>(tree.root()), "bind root", db_);
    step_to_done(st_root.get(), "insert root", db_);
}

Tree SqliteTreeStore::load_tree() const {
    const char *count_nodes = "SELECT COUNT(*) FROM nodes";
    Prepared st_count(db_, count_nodes, "count nodes");
    step_to_row(st_count.get(), "count nodes", db_);
    const std::int64_t total = sqlite3_column_int64(st_count.get(), 0);
    if (total == 0) {
        throw std::runtime_error(kEmptyStoreMessage);
    }

    // Read every node row (ascending stored id) into memory first, then add the
    // nodes to the arena. The stored ids are the ORIGINAL arena ids of the nodes
    // reachable from the root at save time; after a component rebuild the arena
    // holds dead nodes, so the reachable ids can have gaps (e.g. {3, 4} with
    // 0-2 dead). The arena hands out fresh dense ids on load, so every stored id
    // is remapped to its new id and the edge/root rows are translated through
    // the same map — otherwise a gapped save silently reattaches edges to the
    // wrong nodes or throws std::out_of_range (Tree::node) on reload. A dense
    // arena (no rebuild since the last save) makes the map an identity.
    struct NodeRow {
        NodeId stored_id;
        Node node;
    };
    std::vector<NodeRow> rows;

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

        const int col_id = 0;
        const int col_text = 1;
        const int col_leaf = 2;
        const int col_fidelity = 3;
        const int col_loss = 4;
        const int col_subtree_depth = 5;
        const int col_own = 6;

        NodeRow row;
        row.stored_id = static_cast<NodeId>(sqlite3_column_int64(st_nodes.get(), col_id));

        Node &n = row.node;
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

        rows.push_back(std::move(row));
    }

    Tree tree;
    std::vector<NodeId> stored_ids;
    stored_ids.reserve(rows.size());
    for (const NodeRow &row : rows) {
        stored_ids.push_back(row.stored_id);
    }
    // The ONE on-disk -> arena translation (shared with load_hierarchy_state):
    // the rows are read in ascending stored-id order, so the k-th stored id lands
    // on arena id k.
    const std::unordered_map<NodeId, NodeId> remap = dense_remap(stored_ids);
    for (NodeRow &row : rows) {
        const NodeId new_id = tree.add_node(std::move(row.node));
        // The remap and the arena's id assignment must agree; if the load order
        // ever changes, this catches the divergence in Debug instead of silently
        // translating the oracle ids wrong.
        assert(new_id == remap.at(row.stored_id));
        (void)new_id;
    }

    // Translate a stored id through the remap; an edge/root referencing a node
    // that is not among the saved rows is a corrupt store and fails loudly
    // (std::out_of_range — the pre-remap load_tree also threw out_of_range from
    // Tree::node for out-of-bounds ids, and callers depend on that type).
    auto remapped = [&](NodeId stored, const char *what) -> NodeId {
        const auto it = remap.find(stored);
        if (it == remap.end()) {
            throw std::out_of_range(std::string("SqliteTreeStore: corrupt ") + what +
                                    ": references node id " + std::to_string(stored) +
                                    " that is not among the saved nodes");
        }
        return it->second;
    };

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
        const NodeId parent =
            remapped(static_cast<NodeId>(sqlite3_column_int64(st_edges.get(), 0)), "edge");
        const NodeId child =
            remapped(static_cast<NodeId>(sqlite3_column_int64(st_edges.get(), 1)), "edge");
        tree.node(parent).child_ids.push_back(child);
    }

    const char *select_root = "SELECT node_id FROM root LIMIT 1";
    Prepared st_root(db_, select_root, "select root");
    const int rc = sqlite3_step(st_root.get());
    if (rc == SQLITE_ROW) {
        tree.set_root(
            remapped(static_cast<NodeId>(sqlite3_column_int64(st_root.get(), 0)), "root row"));
    } else if (rc != SQLITE_DONE) {
        throw_sqlite("select root", db_);
    } else {
        // rc == SQLITE_DONE: no root row. `total` was checked non-zero above, so
        // the store is corrupt — returning here would hand back a tree with the
        // arena's default root id 0 (a leaf after any rebuild), which the
        // inspector and retrieve would then report as a plausible one-node tree
        // instead of failing loudly (a dangling edge id already throws).
        throw std::runtime_error("SqliteTreeStore: corrupt root row: store holds " +
                                 std::to_string(total) + " node(s) but no root row");
    }

    return tree;
}

void SqliteTreeStore::save_hierarchy_state(const setr::core::HierarchyState &state) {
    exec("BEGIN IMMEDIATE", "begin save_hierarchy_state transaction");
    try {
        exec("DELETE FROM hierarchy_state", "clear hierarchy_state");
        write_hierarchy_rows(state);
        exec("COMMIT", "commit save_hierarchy_state transaction");
    } catch (...) {
        rollback_quiet(db_);
        throw;
    }
}

void SqliteTreeStore::write_hierarchy_rows(const setr::core::HierarchyState &state) {
    if (state.levels.empty()) {
        return;
    }
    const char *insert =
        "INSERT INTO hierarchy_state(level, community_assignment, knn_adjacency, height, "
        "member_ids, member_centroids, parent_ids, leiden_assignment) "
        "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)";
    // Buffers BEFORE the statement (the SQLITE_STATIC lifetime contract) and
    // reused across levels, so a save allocates no blob buffer per level.
    std::vector<std::byte> ca;
    std::vector<std::byte> knn;
    std::vector<std::byte> member_ids;
    std::vector<std::byte> centroids;
    std::vector<std::byte> parent_ids;
    std::vector<std::byte> leiden;

    Prepared st(db_, insert, "insert hierarchy_state");
    for (std::size_t lvl = 0; lvl < state.levels.size(); ++lvl) {
        const auto &per = state.levels[lvl];
        serialize_community_assignment_into(ca, per.community_assignment);
        serialize_knn_adjacency_into(knn, per.knn_adjacency);
        serialize_node_ids_into(member_ids, per.member_ids);
        serialize_member_centroids_into(centroids, per.member_centroids);
        serialize_node_ids_into(parent_ids, per.parent_ids);
        serialize_community_assignment_into(leiden, per.leiden_assignment);
        bind_int64(st.get(), 1, static_cast<std::int64_t>(lvl), "bind hierarchy level", db_);
        bind_blob(st.get(), 2, ca, "bind community_assignment", db_);
        bind_blob(st.get(), 3, knn, "bind knn_adjacency", db_);
        bind_int64(st.get(), 4, static_cast<std::int64_t>(per.height), "bind hierarchy height",
                   db_);
        bind_blob(st.get(), 5, member_ids, "bind member_ids", db_);
        bind_blob(st.get(), 6, centroids, "bind member_centroids", db_);
        bind_blob(st.get(), 7, parent_ids, "bind parent_ids", db_);
        bind_blob(st.get(), 8, leiden, "bind leiden_assignment", db_);
        step_to_done(st.get(), "insert hierarchy_state", db_);
    }
}

setr::core::HierarchyState SqliteTreeStore::load_hierarchy_state(const setr::core::Tree &arena,
                                                                 OracleIdSpace space) const {
    setr::core::HierarchyState out;
    // If the table does not exist (legacy DB) return empty rather than throwing.
    // Check via sqlite_master to avoid parsing error messages.
    try {
        const char *check =
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='hierarchy_state'";
        Prepared st_check(db_, check, "check hierarchy_state table");
        step_to_row(st_check.get(), "check hierarchy_state table", db_);
        const std::int64_t exists = sqlite3_column_int64(st_check.get(), 0);
        if (exists == 0) {
            return out;
        }
    } catch (const std::runtime_error &e) {
        std::string msg = e.what();
        if (msg.find("no such table") != std::string::npos) {
            return out;
        }
        throw;
    }
    // Schema migration (ADR-0023 structural-gap closure): the four nullable
    // oracle columns (member_ids, member_centroids, parent_ids,
    // leiden_assignment) may be absent from a table created by an older build.
    // Probe PRAGMA table_info and ALTER in the missing columns (all nullable
    // BLOB). A read-only store cannot ALTER, so it reports the legacy oracle as
    // absent instead — inside the same guarded block as the SELECT below, whose
    // catch also treats a missing table as "no oracle". Migration is the ONE
    // write a load performs, and it only ever runs on a writable connection.
    try {
        static constexpr const char *kNewColumns[] = {"member_ids", "member_centroids",
                                                      "parent_ids", "leiden_assignment"};
        Prepared st_info(db_, "PRAGMA table_info(hierarchy_state)", "probe hierarchy_state schema");
        std::vector<std::string> present;
        while (true) {
            const int rc = sqlite3_step(st_info.get());
            if (rc == SQLITE_DONE) {
                break;
            }
            if (rc != SQLITE_ROW) {
                throw_sqlite("probe hierarchy_state schema", db_);
            }
            const auto *name = sqlite3_column_text(st_info.get(), 1);
            if (name != nullptr) {
                present.emplace_back(reinterpret_cast<const char *>(name));
            }
        }
        for (const char *column : kNewColumns) {
            if (std::find(present.begin(), present.end(), column) == present.end()) {
                if (read_only_) {
                    // Legacy table on a read-only store: ALTER is impossible and
                    // the new-format SELECT below would fail — report the legacy
                    // oracle as absent (the next writable pass migrates and
                    // rewrites the table).
                    return out;
                }
                exec(("ALTER TABLE hierarchy_state ADD COLUMN " + std::string(column) + " BLOB")
                         .c_str(),
                     "migrate hierarchy_state schema");
            }
        }

        const char *select =
            "SELECT level, community_assignment, knn_adjacency, height, member_ids, "
            "member_centroids, parent_ids, leiden_assignment FROM hierarchy_state ORDER BY level";
        Prepared st(db_, select, "select hierarchy_state");
        // The oracle's member_ids/parent_ids are the node ids of the arena the
        // last save wrote. Two id spaces exist, and the CALLER states which one
        // `arena` is in (see OracleIdSpace). The claim is checked against the
        // arena ONCE, at the first row that actually carries node ids — an empty
        // or absent oracle hands out nothing, so its space claim cannot mislead
        // anyone (and a fresh store paired with a hand-built arena must keep
        // working), while any oracle that IS returned has had its shape checked
        // first. The check is a COUNT/RANGE predicate, not a proof that `arena`
        // is this store's tree: a same-size different arena passes `LoadedTree`
        // and a larger one passes `SavedArena`. See the OracleIdSpace header
        // comment for what that leaves to the caller and why it is safe in-repo.
        const std::vector<NodeId> stored = stored_node_ids(db_);
        const std::unordered_map<NodeId, NodeId> remap = dense_remap(stored);
        bool space_verified = false;
        const auto verify_space_claim = [&space_verified, &stored, &arena, space]() {
            if (space_verified) {
                return;
            }
            space_verified = true;
            if (space == OracleIdSpace::LoadedTree) {
                // load_tree rebuilds a dense arena holding exactly one node per row.
                if (stored.size() != arena.size()) {
                    throw std::runtime_error(
                        "SqliteTreeStore: load_hierarchy_state: OracleIdSpace::LoadedTree requires "
                        "a load_tree arena (" +
                        std::to_string(stored.size()) + " stored row(s) vs arena size " +
                        std::to_string(arena.size()) +
                        "); use OracleIdSpace::SavedArena for the arena a save wrote");
                }
                return;
            }
            // The identity translation can only address `arena` if every stored
            // id is inside it (an append-only arena keeps earlier ids valid, so a
            // larger arena than the store's snapshot is a legal — not a stale —
            // state; only an id past the end is a contradiction).
            for (const NodeId id : stored) {
                if (id >= arena.size()) {
                    throw std::runtime_error(
                        "SqliteTreeStore: load_hierarchy_state: OracleIdSpace::SavedArena but "
                        "stored node id " +
                        std::to_string(id) + " is outside the arena (size " +
                        std::to_string(arena.size()) +
                        "); this arena was renumbered by load_tree — use "
                        "OracleIdSpace::LoadedTree");
                }
            }
        };
        // `false` = an id the store does not hold (a stale oracle saved apart
        // from its arena): the record is unusable, not corrupt.
        const auto translate_ids = [&remap, space](std::vector<NodeId> &ids) {
            for (NodeId &id : ids) {
                const auto it = remap.find(id);
                if (it == remap.end()) {
                    return false;
                }
                if (space == OracleIdSpace::LoadedTree) {
                    id = it->second;  // identity for SavedArena
                }
            }
            return true;
        };
        std::vector<setr::core::PerLevelHierarchyState> levels;
        while (true) {
            const int rc = sqlite3_step(st.get());
            if (rc == SQLITE_DONE) {
                break;
            }
            if (rc != SQLITE_ROW) {
                throw_sqlite("select hierarchy_state", db_);
            }
            const std::int64_t lvl = sqlite3_column_int64(st.get(), 0);
            const void *ca_data = sqlite3_column_blob(st.get(), 1);
            const std::size_t ca_len = static_cast<std::size_t>(sqlite3_column_bytes(st.get(), 1));
            const void *knn_data = sqlite3_column_blob(st.get(), 2);
            const std::size_t knn_len = static_cast<std::size_t>(sqlite3_column_bytes(st.get(), 2));
            const std::uint32_t height =
                static_cast<std::uint32_t>(sqlite3_column_int64(st.get(), 3));
            const void *member_ids_data = sqlite3_column_blob(st.get(), 4);
            const std::size_t member_ids_len =
                static_cast<std::size_t>(sqlite3_column_bytes(st.get(), 4));
            const void *centroids_data = sqlite3_column_blob(st.get(), 5);
            const std::size_t centroids_len =
                static_cast<std::size_t>(sqlite3_column_bytes(st.get(), 5));
            const void *parent_ids_data = sqlite3_column_blob(st.get(), 6);
            const std::size_t parent_ids_len =
                static_cast<std::size_t>(sqlite3_column_bytes(st.get(), 6));
            const void *leiden_data = sqlite3_column_blob(st.get(), 7);
            const std::size_t leiden_len =
                static_cast<std::size_t>(sqlite3_column_bytes(st.get(), 7));
            if (static_cast<std::size_t>(lvl) != levels.size()) {
                throw std::runtime_error(
                    "SqliteTreeStore: corrupt hierarchy_state: non-contiguous level " +
                    std::to_string(lvl));
            }
            // Legacy-row sentinel: any row without the new-format member_ids
            // (NULL or empty — pre-migration rows, or an old DB on a read-only
            // store where ALTER was skipped) means the oracle predates the
            // per-level incremental format. Report the oracle as ABSENT: the
            // next pass full-rebuilds and rewrites the table in the new format.
            if (member_ids_data == nullptr || member_ids_len == 0) {
                std::fprintf(stderr,
                             "SqliteTreeStore: hierarchy_state holds a pre-incremental-format row "
                             "(level %lld, no member_ids) — treating the oracle as absent; the "
                             "next maintenance pass full-rebuilds it\n",
                             static_cast<long long>(lvl));
                return setr::core::HierarchyState{};
            }
            setr::core::PerLevelHierarchyState per;
            per.community_assignment =
                deserialize_community_assignment(ca_data, ca_len, "community_assignment blob");
            per.knn_adjacency = deserialize_knn_adjacency(knn_data, knn_len, "knn_adjacency blob");
            per.height = height;
            per.member_ids =
                deserialize_node_ids(member_ids_data, member_ids_len, "member_ids blob");
            per.member_centroids = deserialize_member_centroids(centroids_data, centroids_len,
                                                                "member_centroids blob");
            per.parent_ids =
                deserialize_node_ids(parent_ids_data, parent_ids_len, "parent_ids blob");
            per.leiden_assignment =
                deserialize_community_assignment(leiden_data, leiden_len, "leiden_assignment blob");
            // This row carries node ids, so the caller's space claim is about to
            // matter: check it against `arena` before translating anything.
            verify_space_claim();
            // A record whose ids do not all name a node the store holds (an
            // oracle saved apart from its arena) is unusable: report the whole
            // oracle as ABSENT and say so, exactly like the legacy sentinel
            // above — never return a partially translated record.
            if (!translate_ids(per.member_ids) || !translate_ids(per.parent_ids)) {
                std::fprintf(stderr,
                             "SqliteTreeStore: hierarchy_state level %lld references node ids the "
                             "store does not hold — treating the oracle as absent; the next "
                             "maintenance pass full-rebuilds it\n",
                             static_cast<long long>(lvl));
                return setr::core::HierarchyState{};
            }
            levels.push_back(std::move(per));
        }
        out.levels = std::move(levels);
    } catch (const std::runtime_error &e) {
        std::string msg = e.what();
        if (msg.find("no such table") != std::string::npos) {
            return setr::core::HierarchyState{};
        }
        throw;
    }
    return out;
}

void SqliteTreeStore::save_tree_with_hierarchy(const setr::core::Tree &tree,
                                               const setr::core::HierarchyState &state) {
    exec("BEGIN IMMEDIATE", "begin save_tree_with_hierarchy transaction");
    try {
        exec("DELETE FROM nodes", "clear nodes");
        exec("DELETE FROM edges", "clear edges");
        exec("DELETE FROM root", "clear root");
        exec("DELETE FROM hierarchy_state", "clear hierarchy_state");
        write_tree_rows(tree);
        write_hierarchy_rows(state);
        exec("COMMIT", "commit save_tree_with_hierarchy transaction");
    } catch (...) {
        rollback_quiet(db_);
        throw;
    }
}

}  // namespace setr::store
