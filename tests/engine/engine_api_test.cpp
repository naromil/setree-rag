// The engine's C ABI — apps/server/native/engine_api.{hpp,cpp}, the
// setr_engine_{create,call,destroy,free} surface the merged Bun app loads via
// bun:ffi. It is the ONE boundary every tool call crosses, and the only one the
// TypeScript side cannot test (EngineClient never dlopens in bun tests), so this
// suite drives the real shared library exactly as bun does: build the config
// JSON, create, call, release every returned buffer with setr_engine_free,
// destroy.
//
// Zero-dependency assert harness (mirrors the neighbouring engine tests):
// CHECK macro + main returning failure. nlohmann/json parses the engine's wire
// results (the C ABI's contract IS JSON), and it is the same library the engine
// itself uses.
//
// The maintenance seam is DRIVEN from here rather than by an engine thread: the
// engine hosts none, so a queued insert is applied only by an explicit
// `maintenance_run` call, which is what these suites issue.
//
// Asset gating: booting the engine constructs the real OnnxEmbedder. main() runs
// `run_asset_path_precedence` and `run_error_shapes_without_asset` FIRST (they
// need no model), then probes for model.onnx and exits 77 (ctest's
// SKIP_RETURN_CODE) before the three suites that boot a handle:
// `run_handle_lifecycle`, `run_mojibake_payload_round_trip` and
// `run_embedder_materialized_at_create`. A failure among the two always-running
// suites fails the test instead of skipping it. CONSEQUENCE worth knowing: in a
// model-less run the engine-side invalid-UTF-8 defence is not exercised at all,
// because the mojibake round trip is the only coverage of the serializer's
// replace policy.
//
// Debug builds are ASan+UBSan instrumented, so a leaked or double-freed result
// buffer, a use-after-free on a destroyed handle, or a null-pointer dereference
// (the old dup_string OOM path) fails this test rather than passing quietly.

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include "engine_api.hpp"
#include "setr/core/tree.hpp"
#include "setr/embed/onnx_embedder.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace core = setr::core;
namespace embed = setr::embed;
namespace store = setr::store;

namespace {

using nlohmann::json;

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

// Parses an engine result without throwing (a malformed result is a CHECK
// failure, not a crash).
json parse_or_discard(const char *text) {
    return json::parse(text, nullptr, /*allow_exceptions=*/false);
}

// A unique temp db path under the system temp dir; removed on destruction.
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_engine_api_test_" +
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

// An environment variable's current value (nullopt when unset) plus restore,
// for the resolution-precedence group.
struct SavedEnv {
    std::string name;
    std::optional<std::string> value;
    explicit SavedEnv(const char *name_) : name(name_) {
        const char *v = std::getenv(name.c_str());
        if (v != nullptr) {
            value = std::string(v);
        }
    }
    ~SavedEnv() {
        if (value.has_value()) {
            ::setenv(name.c_str(), value->c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
};

// -----------------------------------------------------------------------------------
// Asset path resolution precedence (no model asset needed)
// -----------------------------------------------------------------------------------

void run_asset_path_precedence() {
    const SavedEnv saved_model("SETR_ALL_MINILM_MODEL_PATH");
    const SavedEnv saved_vocab("SETR_ALL_MINILM_VOCAB_PATH");
    const SavedEnv saved_dir("SETR_ALL_MINILM_ASSET_DIR");

    // Layer 2: SETR_ALL_MINILM_ASSET_DIR moves BOTH defaults.
    ::unsetenv("SETR_ALL_MINILM_MODEL_PATH");
    ::unsetenv("SETR_ALL_MINILM_VOCAB_PATH");
    ::setenv("SETR_ALL_MINILM_ASSET_DIR", "/tmp/setr_asset_dir_probe", 1);
    CHECK(embed::default_all_minilm_model_path() == "/tmp/setr_asset_dir_probe/model.onnx",
          "SETR_ALL_MINILM_ASSET_DIR must resolve the model path", "asset precedence");
    CHECK(embed::default_all_minilm_vocab_path() == "/tmp/setr_asset_dir_probe/vocab.txt",
          "SETR_ALL_MINILM_ASSET_DIR must resolve the vocab path", "asset precedence");

    // Layer 1: the explicit per-file variable wins over the asset directory, and
    // only for its own file.
    ::setenv("SETR_ALL_MINILM_MODEL_PATH", "/tmp/setr_model_probe.onnx", 1);
    CHECK(embed::default_all_minilm_model_path() == "/tmp/setr_model_probe.onnx",
          "the explicit model path must win over the asset dir", "asset precedence");
    CHECK(embed::default_all_minilm_vocab_path() == "/tmp/setr_asset_dir_probe/vocab.txt",
          "the explicit model path must not affect the vocab path", "asset precedence");
}

// -----------------------------------------------------------------------------------
// create/call/destroy error shapes that need NO model asset
// -----------------------------------------------------------------------------------

void run_error_shapes_without_asset() {
    // A null config document is not an object.
    {
        char *result = setr_engine_create(nullptr);
        CHECK(result != nullptr, "create must never return null", "create null config");
        const json doc = parse_or_discard(result);
        CHECK(!doc.is_discarded() && doc.value("ok", true) == false &&
                  doc.value("error", std::string()) ==
                      "engine config: config_json must be an object",
              "a null config_json must return the object-shape error", "create null config");
        setr_engine_free(result);
    }
    // A non-object document is the same error.
    {
        char *result = setr_engine_create("[1, 2]");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", true) == false && doc.value("error", std::string()) ==
                                                    "engine config: config_json must be an object",
              "a non-object config_json must return the object-shape error", "create array");
        setr_engine_free(result);
    }
    // An unparseable document gets the pinned parse-error detail.
    {
        char *result = setr_engine_create("{ not json");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", true) == false &&
                  doc.value("error", std::string()) == "engine config: JSON parse error",
              "an unparseable config_json must return the pinned parse error", "create parse");
        setr_engine_free(result);
    }
    // db_path is the one required override.
    {
        char *result = setr_engine_create("{}");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", true) == false &&
                  doc.value("error", std::string()) == "engine config: missing db_path",
              "an absent db_path must fail create", "create missing db");
        setr_engine_free(result);
    }
    // An unopenable db path fails create with the store's error (the store is
    // opened BEFORE the embedder, so this needs no model asset).
    {
        const TempDb db;
        const std::string missing_dir = (db.path.string() + ".no-such-dir");
        const json cfg{{"overrides", {{"db_path", missing_dir + "/x.db"}}}};
        char *result = setr_engine_create(cfg.dump().c_str());
        const json doc = parse_or_discard(result);
        const std::string error = doc.value("error", std::string());
        CHECK(doc.value("ok", true) == false && error.find("cannot open") != std::string::npos,
              "an unopenable db_path must fail create with the store error", "create bad db");
        setr_engine_free(result);
    }
    // A null handle (and null op/args) is an internal error, never a crash.
    {
        char *result = setr_engine_call(nullptr, "stats", "{}");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", true) == false && doc.value("kind", std::string()) == "internal",
              "a null handle must return the internal shape", "call null handle");
        setr_engine_free(result);
    }
    {
        char *result = setr_engine_call(nullptr, nullptr, nullptr);
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", true) == false && doc.value("kind", std::string()) == "internal",
              "null op/args must return the internal shape", "call null args");
        setr_engine_free(result);
    }
    // setr_engine_free tolerates null.
    setr_engine_free(nullptr);
    // A never-created handle destroy is a no-op.
    setr_engine_destroy(nullptr);
}

// -----------------------------------------------------------------------------------
// The full lifecycle on a real handle (needs the model asset)
// -----------------------------------------------------------------------------------

void run_handle_lifecycle() {
    const TempDb db;
    const std::filesystem::path model_path = embed::default_all_minilm_model_path();
    const std::filesystem::path vocab_path = embed::default_all_minilm_vocab_path();
    const json cfg{{"overrides",
                    {{"db_path", db.path.string()},
                     {"model_path", model_path.string()},
                     {"vocab_path", vocab_path.string()}}}};
    const std::string config_json = cfg.dump();

    char *created = setr_engine_create(config_json.c_str());
    CHECK(created != nullptr, "create must never return null", "lifecycle");
    const json created_doc = parse_or_discard(created);
    setr_engine_free(created);
    CHECK(created_doc.value("ok", false) == true && created_doc["handle"].is_string(),
          "create must return ok with a handle", "lifecycle");
    if (g_failures != 0) {
        return;  // no usable handle; every later assertion would cascade
    }
    const auto handle = reinterpret_cast<void *>(
        static_cast<std::uintptr_t>(std::stoull(created_doc["handle"].get<std::string>())));

    // stats on the fresh (empty) store: a lock-free reader result.
    {
        char *result = setr_engine_call(handle, "stats", "{}");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", false) == true && doc.value("isError", true) == false &&
                  doc.value("content", std::string()) == "empty tree: 0 nodes",
              "stats on a fresh db must report the empty tree", "lifecycle stats");
        setr_engine_free(result);
    }
    // A semantic rejection is ok:true with isError:true (the tool-result shape).
    {
        char *result = setr_engine_call(handle, "retrieve", R"({"prompt":""})");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", false) == true && doc.value("isError", false) == true &&
                  doc.value("content", std::string()).find("prompt must not be empty") !=
                      std::string::npos,
              "a blank prompt must be a tool-level isError result", "lifecycle retrieve");
        setr_engine_free(result);
    }
    // Unknown ops, unparseable arguments and non-object arguments are internal
    // errors (they never reach a handler).
    for (const auto &[op, args] : std::initializer_list<std::pair<const char *, const char *>>{
             {"bogus_op", "{}"}, {"stats", "{"}, {"stats", "[1]"}, {"stats", "null"}}) {
        char *result = setr_engine_call(handle, op, args);
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", true) == false && doc.value("kind", std::string()) == "internal",
              "an unknown op or malformed args must be an internal error", "lifecycle internal");
        setr_engine_free(result);
    }
    // A missing required key reaches nlohmann's .at(), whose out_of_range derives
    // from std::exception (NOT std::logic_error), so it is an INTERNAL error: the
    // "handler" kind covers only the allowlisted std::invalid_argument/
    // runtime_error/logic_error family. Shape validation is the TS layer's job.
    // The cause rides along in `text` so the failure is diagnosable client-side
    // instead of being swallowed into an opaque kind.
    {
        char *result = setr_engine_call(handle, "retrieve", "{}");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", true) == false && doc.value("kind", std::string()) == "internal",
              "a missing required key must be an internal error, not a handler error",
              "lifecycle internal");
        CHECK(!doc.value("text", std::string()).empty(),
              "an internal error from a caught exception must carry its cause", "lifecycle cause");
        setr_engine_free(result);
    }
    // A budget below the semantic minimum is a tool-level isError result (the
    // documented boundary reject), and retrieve on the empty tree is a successful
    // empty context — the two ends of the ops' result contract.
    {
        char *result = setr_engine_call(handle, "retrieve", R"({"prompt":"hello","budget":0})");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", false) == true && doc.value("isError", false) == true &&
                  doc.value("content", std::string()) == "retrieve: budget must be at least 1",
              "budget 0 must be the pinned tool-level isError", "lifecycle budget");
        setr_engine_free(result);
    }
    {
        char *result = setr_engine_call(handle, "retrieve", R"({"prompt":"hello"})");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", false) == true && doc.value("isError", true) == false &&
                  doc.value("content", std::string()).empty(),
              "retrieve on an empty tree must succeed with an empty context", "lifecycle empty");
        setr_engine_free(result);
    }
    // The engine boots without LLM config: trigger_maintain answers with the
    // pinned isError instead of a handler throw.
    {
        char *result = setr_engine_call(handle, "trigger_maintain", "{}");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", false) == true && doc.value("isError", false) == true &&
                  doc.value("content", std::string()).find("TargetLLM not configured") !=
                      std::string::npos,
              "trigger_maintain without an LLM must be the pinned isError", "lifecycle llm gate");
        setr_engine_free(result);
    }

    // maintenance_run on a fresh, empty queue with nothing requested is a no-op:
    // it reports no pass, no mutation, no lines on either channel, and an
    // applied-count of zero per kind — and its payload always rides the wire.
    {
        char *result = setr_engine_call(handle, "maintenance_run", "{}");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", false) == true && doc.value("isError", true) == false &&
                  doc.value("content", std::string()).empty(),
              "a no-op maintenance_run must succeed with an empty content", "lifecycle run");
        const json payload = doc.value("payload", json::object());
        CHECK(payload.is_object() && payload["applied"].is_object() &&
                  payload["applied"]["insert"].get<std::size_t>() == 0 &&
                  payload["applied"]["build"].get<std::size_t>() == 0 &&
                  payload["applied"]["reset"].get<std::size_t>() == 0 &&
                  payload["mutated"].get<bool>() == false &&
                  payload["maintain"].get<bool>() == false && payload["messages"].empty() &&
                  payload["failures"].empty() && payload["pass"].is_object(),
              "the run payload must carry the applied counts, the flags, the progress and failure "
              "lines and the pass counters",
              "lifecycle run");
        setr_engine_free(result);
    }
    // A queued insert is applied by ONE maintenance_run (the engine has no thread
    // to do it), and the tool result then serves the mutated snapshot.
    {
        char *queued =
            setr_engine_call(handle, "insert", R"({"assertion":"the tower is in paris"})");
        const json queued_doc = parse_or_discard(queued);
        CHECK(queued_doc.value("ok", false) == true && queued_doc.value("isError", true) == false &&
                  queued_doc.value("content", std::string()) == "insert queued",
              "the insert must be an immediate enqueue ack", "lifecycle insert");
        setr_engine_free(queued);

        char *run = setr_engine_call(handle, "maintenance_run", "{}");
        const json run_doc = parse_or_discard(run);
        CHECK(
            run_doc.value("ok", false) == true && run_doc.value("isError", true) == false &&
                run_doc.value("payload", json::object())["applied"]["insert"].get<std::size_t>() ==
                    1 &&
                run_doc.value("payload", json::object())["mutated"].get<bool>() == true,
            "the run must apply the queued insert and report it", "lifecycle run");
        CHECK(run_doc.value("payload", json::object())["messages"].size() == 1 &&
                  run_doc.value("payload", json::object())["messages"][0]
                      .get<std::string>()
                      .starts_with("inserted: id="),
              "the applied insert must travel in payload.messages", "lifecycle run");
        setr_engine_free(run);

        char *stats = setr_engine_call(handle, "stats", "{}");
        const json stats_doc = parse_or_discard(stats);
        CHECK(stats_doc.value("ok", false) == true && stats_doc.value("isError", true) == false &&
                  stats_doc.value("content", std::string()).find("nodes=2 leaves=1") !=
                      std::string::npos,
              "the published snapshot must serve the applied insert", "lifecycle run");
        setr_engine_free(stats);
    }

    // destroy is idempotent per handle: the second call must not double free
    // (ASan fails the test if it does), and a later call with the same pointer
    // value must not resurrect anything.
    setr_engine_destroy(handle);
    setr_engine_destroy(handle);
}

// -----------------------------------------------------------------------------------
// Payload robustness: node text is arbitrary bytes, and retrieve/stats must
// survive it (needs the model asset)
// -----------------------------------------------------------------------------------

// A 384-dim unit basis embedding (the all-MiniLM-L6-v2 hidden size: the prompt
// embedding produced by the real embedder is 384-dim, and capability_score
// rejects a node vector of any other size).
core::Embedding basis_embedding(std::size_t hot) {
    std::vector<float> values(384, 0.0F);
    values[hot] = 1.0F;
    return core::Embedding{std::move(values)};
}

// Builds a db whose node text is NOT valid UTF-8, the way a real corpus does: the
// store's TEXT binding keeps the bytes verbatim (source corpora contain mojibake —
// see docs/benchmarks.md), while the MCP wire format is JSON text and can only
// carry valid UTF-8.
void write_db_with_mojibake(const std::filesystem::path &db_path) {
    {
        store::SqliteTreeStore store(db_path);
        core::Tree t;
        core::Node root;
        root.text = "root";
        root.is_leaf = false;
        root.own_embedding = basis_embedding(0);
        t.add_node(std::move(root));  // id 0
        core::Node l1;
        l1.text = "leaf one";
        l1.is_leaf = true;
        l1.own_embedding = basis_embedding(1);
        t.add_node(std::move(l1));  // id 1
        core::Node l2;
        l2.text = "leaf two";
        l2.is_leaf = true;
        l2.own_embedding = basis_embedding(2);
        t.add_node(std::move(l2));  // id 2
        t.node(0).child_ids = {1, 2};
        t.set_root(0);
        store.save_tree(t);
    }
    // 0xE9 begins a 3-byte sequence and 0x20 is not a continuation byte: invalid
    // UTF-8 that a Latin-1-sourced corpus produces routinely.
    sqlite3 *raw = nullptr;
    CHECK(sqlite3_open(db_path.c_str(), &raw) == SQLITE_OK, "open raw connection", "mojibake");
    const char *update = "UPDATE nodes SET text = 'hi ' || CAST(x'E920' AS TEXT) || ' there', "
                         "own_embedding = own_embedding";
    CHECK(sqlite3_exec(raw, update, nullptr, nullptr, nullptr) == SQLITE_OK,
          "install invalid UTF-8 node text", "mojibake");
    sqlite3_close(raw);
}

void run_mojibake_payload_round_trip() {
    const TempDb db;
    write_db_with_mojibake(db.path);
    const json cfg{{"overrides",
                    {{"db_path", db.path.string()},
                     {"model_path", embed::default_all_minilm_model_path().string()},
                     {"vocab_path", embed::default_all_minilm_vocab_path().string()}}}};
    const std::string config_json = cfg.dump();

    char *created = setr_engine_create(config_json.c_str());
    const json created_doc = parse_or_discard(created);
    setr_engine_free(created);
    CHECK(created_doc.value("ok", false) == true, "create on a mojibake db must succeed",
          "mojibake");
    if (created_doc.value("ok", false) != true) {
        return;
    }
    const auto handle = reinterpret_cast<void *>(
        static_cast<std::uintptr_t>(std::stoull(created_doc["handle"].get<std::string>())));

    // Apply the boot tree through one maintenance_run before reading: the mojibake
    // db holds a tree, and the run republishes it as the reader snapshot (the
    // engine publishes its own boot tree too, so this only proves the run path
    // serves corrupt text just as safely).
    {
        char *run = setr_engine_call(handle, "maintenance_run", "{}");
        const json run_doc = parse_or_discard(run);
        CHECK(run_doc.value("ok", false) == true && run_doc.value("isError", true) == false,
              "a maintenance_run over corrupt-UTF-8 persisted text must succeed", "mojibake");
        setr_engine_free(run);
    }

    // retrieve: the assembled context contains the corrupt text. Serializing it
    // must NOT fail the call (strict JSON dumping raises type_error.316 on
    // invalid UTF-8, which used to surface as an opaque internal error).
    {
        char *result = setr_engine_call(handle, "retrieve", R"({"prompt":"where is the tower"})");
        const json doc = parse_or_discard(result);
        const std::string content = doc.value("content", std::string());
        CHECK(doc.value("ok", false) == true && doc.value("isError", true) == false,
              "retrieve over corrupt-UTF-8 node text must return a real result", "mojibake");
        CHECK(content.find("\xEF\xBF\xBD") != std::string::npos,
              "the invalid bytes must be replaced by U+FFFD, not dropped or fatal", "mojibake");
        CHECK(content.find("leaf one") != std::string::npos ||
                  content.find("leaf two") != std::string::npos ||
                  content.find("hi ") != std::string::npos,
              "valid text in the same payload must survive unchanged", "mojibake");
        setr_engine_free(result);
    }
    // stats echoes the root's text through the same serialization path.
    {
        char *result = setr_engine_call(handle, "stats", "{}");
        const json doc = parse_or_discard(result);
        CHECK(doc.value("ok", false) == true && doc.value("isError", true) == false,
              "stats over corrupt-UTF-8 node text must return a real result", "mojibake stats");
        setr_engine_free(result);
    }
    setr_engine_destroy(handle);
}

// The one-time model cost must be paid at create, so no query pays it inside its
// own latency budget (ADR-0005 §5). Proven mechanically, not by timing: after
// create, the model file is GONE and the query path still works — nothing in the
// query window touches the model file (session construction and the warm-up
// inference both already happened at create).
void run_embedder_materialized_at_create() {
    const TempDb db;
    // Work on a private copy so the shared, committed asset is never touched.
    const std::filesystem::path model = embed::default_all_minilm_model_path();
    const std::filesystem::path vocab = embed::default_all_minilm_vocab_path();
    const std::filesystem::path scratch = std::filesystem::temp_directory_path() /
                                          ("setr_engine_api_assets_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::create_directories(scratch, ec);
    const std::filesystem::path model_copy = scratch / "model.onnx";
    const std::filesystem::path vocab_copy = scratch / "vocab.txt";
    std::filesystem::copy_file(model, model_copy, std::filesystem::copy_options::overwrite_existing,
                               ec);
    CHECK(!ec, "the test must be able to copy the model asset", "materialized");
    std::filesystem::copy_file(vocab, vocab_copy, std::filesystem::copy_options::overwrite_existing,
                               ec);
    CHECK(!ec, "the test must be able to copy the vocab asset", "materialized");

    const json cfg{{"overrides",
                    {{"db_path", db.path.string()},
                     {"model_path", model_copy.string()},
                     {"vocab_path", vocab_copy.string()}}}};
    char *created = setr_engine_create(cfg.dump().c_str());
    const json created_doc = parse_or_discard(created);
    setr_engine_free(created);
    CHECK(created_doc.value("ok", false) == true, "create must succeed", "materialized");

    // Remove the model bytes from disk: from here on, anything that still needs
    // to open the model file fails.
    std::filesystem::remove(model_copy, ec);
    CHECK(!ec, "the model copy must be removable", "materialized");

    if (created_doc.value("ok", false) == true) {
        const auto handle = reinterpret_cast<void *>(
            static_cast<std::uintptr_t>(std::stoull(created_doc["handle"].get<std::string>())));
        char *result =
            setr_engine_call(handle, "insert", R"({"assertion":"the tower is in paris"})");
        setr_engine_free(result);  // queued; the caller drives the pass
        // The engine hosts no thread: the queued insert is applied by ONE
        // maintenance_run call, which must work without the model file on disk
        // exactly like every other call after create.
        char *run = setr_engine_call(handle, "maintenance_run", "{}");
        const json run_doc = parse_or_discard(run);
        CHECK(
            run_doc.value("ok", false) == true && run_doc.value("isError", true) == false &&
                run_doc.value("payload", json::object())["applied"]["insert"].get<std::size_t>() ==
                    1,
            "the queued insert must apply without the model file", "materialized");
        setr_engine_free(run);
        char *retrieved =
            setr_engine_call(handle, "retrieve", R"({"prompt":"where is the tower"})");
        const json doc = parse_or_discard(retrieved);
        CHECK(doc.value("ok", false) == true && doc.value("isError", true) == false,
              "retrieve must work without the model file once the engine exists", "materialized");
        setr_engine_free(retrieved);
        setr_engine_destroy(handle);
    }
    std::filesystem::remove_all(scratch, ec);
}

}  // namespace

int main() {
    run_asset_path_precedence();
    run_error_shapes_without_asset();

    // Everything below boots the engine, which constructs the real OnnxEmbedder:
    // without the model asset the suite SKIPs (77) — but only when the checks
    // above passed, so an asset-less run still catches boundary regressions.
    // What the skip hides: the handle lifecycle, the mojibake/UTF-8 round trip
    // (the only engine-side coverage of the serializer's replace policy) and the
    // embedder-materialized-at-create probe.
    const std::filesystem::path model = embed::default_all_minilm_model_path();
    if (!std::filesystem::exists(model)) {
        std::fprintf(stderr,
                     "setr-engine-api-test: SKIP: model '%s' not present; skipping the engine "
                     "lifecycle (fetch with scripts/fetch_all_minilm_l6_v2.sh)\n",
                     model.string().c_str());
        if (g_failures == 0) {
            return 77;
        }
        std::fprintf(stderr, "setr-engine-api-test: %d CHECK(S) FAILED\n", g_failures);
        return EXIT_FAILURE;
    }

    run_handle_lifecycle();
    run_mojibake_payload_round_trip();
    run_embedder_materialized_at_create();

    if (g_failures == 0) {
        std::printf("setr-engine-api-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-engine-api-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
