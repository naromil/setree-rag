#include "engine_api.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "config.hpp"
#include "engine_ops.hpp"
#include "maintenance_worker.hpp"
#include "setr/core/tree.hpp"
#include "setr/embed/onnx_embedder.hpp"
#include "setr/maintain/openai_compatible_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace app = setr::app;
namespace core = setr::core;
namespace embed = setr::embed;
namespace maintain = setr::maintain;
namespace store = setr::store;

namespace {

using nlohmann::json;

std::string env_or_empty(const char *name) {
    const char *value = std::getenv(name);
    return (value == nullptr) ? std::string() : std::string(value);
}

// All result strings cross the FFI boundary malloc'd; setr_engine_free releases
// them. dup_string never returns null for the (bounded) engine results.
char *dup_string(const std::string &s) {
    char *p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p == nullptr) {
        return nullptr;
    }
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

json internal_error() {
    return json{{"ok", false}, {"kind", "internal"}};
}

json handler_error(const std::string &what) {
    return json{{"ok", false}, {"kind", "handler"}, {"text", what}};
}

json create_error(const std::string &detail) {
    return json{{"ok", false}, {"error", detail}};
}

// main.cpp boot-order model/vocab resolution: a given path wins; else the env
// override; else the vendored asset (embed::default_all_minilm_*_path honors
// the SETR_ALL_MINILM_* env vars).
std::filesystem::path resolve_model_path(const app::CliOptions &opts) {
    return opts.model_path.empty() ? embed::default_all_minilm_model_path() : opts.model_path;
}
std::filesystem::path resolve_vocab_path(const app::CliOptions &opts) {
    return opts.vocab_path.empty() ? embed::default_all_minilm_vocab_path() : opts.vocab_path;
}

// The engine handle owns the exact objects of the former main.cpp boot order;
// members are declared in BOOT order so destruction runs in REVERSE boot order
// (the worker — declared last — stops and joins first, mirroring main.cpp's
// worker.stop() before scope exit). The worker is a unique_ptr so it can be
// constructed in the ctor body AFTER the tree is loaded (main.cpp order); the
// LLM is emplaced in the body too (OpenAiCompatibleLlm is non-movable, so it is
// never returned by value — exactly like main.cpp's llm.emplace).
struct EngineHandle {
    app::CliOptions opts;
    app::ServerConfig cfg;
    store::SqliteTreeStore tree_store;
    embed::OnnxEmbedder embedder;
    core::Tree tree;
    core::Calibration calib;
    std::optional<maintain::OpenAiCompatibleLlm> llm;
    std::mutex mutation_mutex;
    std::atomic<std::shared_ptr<const core::Tree>> tree_snapshot{
        std::make_shared<const core::Tree>()};
    std::unique_ptr<app::MaintenanceWorker> worker;

    EngineHandle(app::CliOptions o, app::ServerConfig c, std::vector<std::string> &warnings)
        : opts(std::move(o)), cfg(c),
          tree_store(opts.db_path),  // throws runtime_error if unopenable
          embedder(resolve_model_path(opts), resolve_vocab_path(opts)),  // throws if absent
          calib(cfg.beta, cfg.tau) {
        // The Target LLM is OPTIONAL: built only when llm_base_url is non-empty.
        // The API key is env-first (SETR_LLM_API_KEY); the passed override wins.
        // The transport timeout defaults to kDefaultLlmTimeoutS unless
        // llm_timeout_s was given — a WALL-CLOCK bound on one request, never a
        // size bound.
        if (!opts.llm_base_url.empty()) {
            maintain::OpenAiCompatibleLlmConfig config;
            config.base_url = opts.llm_base_url;
            config.model = opts.llm_model;
            config.api_key =
                opts.llm_api_key.empty() ? env_or_empty("SETR_LLM_API_KEY") : opts.llm_api_key;
            config.context_window = cfg.context_window;
            llm.emplace(std::move(config),
                        opts.llm_timeout_s.value_or(maintain::kDefaultLlmTimeoutS));
        }
        // The one discriminated catch in the wiring: the pinned "no nodes"
        // message means a fresh database — start with an empty tree and a
        // warning; ANY other exception rethrows (fail fast, no blanket catch).
        try {
            tree = tree_store.load_tree();
        } catch (const std::runtime_error &ex) {
            if (std::string_view(ex.what()) != store::kEmptyStoreMessage) {
                throw;
            }
            warnings.push_back(std::string(ex.what()) + " — starting with an empty tree");
        }
        // The worker: sole writer to the tree; takes the LLM pointer (null when
        // none is configured — mutations apply but no pass ever runs). Started
        // right away, exactly like the old server boot.
        worker = std::make_unique<app::MaintenanceWorker>(
            tree, embedder, llm.has_value() ? &*llm : nullptr, tree_store, calib, cfg.epsilon,
            cfg.faithfulness_threshold, cfg.max_concurrency, mutation_mutex, cfg.resolution,
            cfg.k_neighbors, &tree_snapshot);
        worker->start();
        // Publish the tree loaded from the store (or the empty arena on a fresh
        // db) as the INITIAL snapshot: readers serve the snapshot lock-free, so
        // without this a restart on a non-empty db serves an empty tree until
        // the first mutation drain republishes.
        tree_snapshot.store(std::make_shared<const core::Tree>(tree));
    }
};

// Shared reader for the STRING-typed override keys. `StringLike` is std::string
// (llm_base_url/llm_model/llm_api_key) or std::filesystem::path (db_path/
// model_path/vocab_path) — both accept a JSON string, and assignment from the
// parsed std::string reaches either field type. `""`/absent = not given
// (mirrors env-empty semantics). Returns an error detail on a type mismatch.
template <typename StringLike>
std::optional<std::string> read_string_override(const json &overrides, const char *key,
                                                StringLike &into) {
    const auto it = overrides.find(key);
    if (it == overrides.end()) {
        return std::nullopt;
    }
    if (!it->is_string()) {
        return std::string("engine config: override \"") + key + "\" must be a string";
    }
    into = it->get<std::string>();
    return std::nullopt;
}

// Shared reader for the INTEGER-REQUIRED override keys (llm_timeout_s,
// default_budget, max_concurrency, context_window): accepts signed or unsigned
// JSON integers, rejects floats with the key-specific pinned message. `convert`
// receives the value as int64_t and stores it on `opts` with the field's own
// conversion (the optional<long>/optional<size_t> members keep their explicit
// casts).
template <typename Convert>
std::optional<std::string> read_integer_override(const json &overrides, const char *key,
                                                 Convert convert) {
    const auto it = overrides.find(key);
    if (it == overrides.end()) {
        return std::nullopt;
    }
    if (!it->is_number_integer() && !it->is_number_unsigned()) {
        return std::string("engine config: override \"") + key + "\" must be an integer";
    }
    convert(it->get<std::int64_t>());
    return std::nullopt;
}

// Shared reader for the FLOAT override keys (beta/tau): accepts any JSON number.
// The value rides JSON as a double and is narrowed at the call site — the same
// double -> float cast the old direct get<float>() performed internally.
template <typename Convert>
std::optional<std::string> read_float_override(const json &overrides, const char *key,
                                               Convert convert) {
    const auto it = overrides.find(key);
    if (it == overrides.end()) {
        return std::nullopt;
    }
    if (!it->is_number()) {
        return std::string("engine config: override \"") + key + "\" must be a number";
    }
    convert(it->get<double>());
    return std::nullopt;
}

// Builds the merged app::CliOptions from the config_json document. TS already
// validated grammar/bounds — this maps values onto CliOptions without re-parsing
// strings. Returns an error detail on structural violations only.
std::optional<std::string> build_options(const json &doc, app::CliOptions &opts) {
    if (const auto it = doc.find("config_file"); it != doc.end()) {
        if (!it->is_string()) {
            return std::string("engine config: \"config_file\" must be a string");
        }
        const std::string config_file = it->get<std::string>();
        if (!config_file.empty()) {
            opts.config_path = config_file;
            opts.config_given = true;
        }
    }
    const json overrides = doc.value("overrides", json::object());
    if (!overrides.is_object()) {
        return std::string("engine config: \"overrides\" must be an object");
    }
    if (std::optional<std::string> error =
            read_string_override(overrides, "db_path", opts.db_path)) {
        return error;
    }
    // db_path is the one REQUIRED override (the app always boots with --db).
    if (opts.db_path.empty()) {
        return std::string("engine config: missing db_path");
    }
    if (std::optional<std::string> error =
            read_string_override(overrides, "model_path", opts.model_path)) {
        return error;
    }
    if (std::optional<std::string> error =
            read_string_override(overrides, "vocab_path", opts.vocab_path)) {
        return error;
    }
    if (std::optional<std::string> error =
            read_string_override(overrides, "llm_base_url", opts.llm_base_url)) {
        return error;
    }
    if (std::optional<std::string> error =
            read_string_override(overrides, "llm_model", opts.llm_model)) {
        return error;
    }
    if (std::optional<std::string> error =
            read_string_override(overrides, "llm_api_key", opts.llm_api_key)) {
        return error;
    }
    if (std::optional<std::string> error =
            read_integer_override(overrides, "llm_timeout_s", [&opts](std::int64_t v) {
                opts.llm_timeout_s = static_cast<long>(v);
            })) {
        return error;
    }
    if (std::optional<std::string> error = read_float_override(
            overrides, "beta", [&opts](double v) { opts.beta = static_cast<float>(v); })) {
        return error;
    }
    if (std::optional<std::string> error = read_float_override(
            overrides, "tau", [&opts](double v) { opts.tau = static_cast<float>(v); })) {
        return error;
    }
    if (std::optional<std::string> error =
            read_integer_override(overrides, "default_budget", [&opts](std::int64_t v) {
                opts.default_budget = static_cast<std::size_t>(v);
            })) {
        return error;
    }
    if (std::optional<std::string> error =
            read_integer_override(overrides, "max_concurrency", [&opts](std::int64_t v) {
                opts.max_concurrency = static_cast<std::size_t>(v);
            })) {
        return error;
    }
    if (std::optional<std::string> error =
            read_integer_override(overrides, "context_window", [&opts](std::int64_t v) {
                opts.context_window = static_cast<std::size_t>(v);
            })) {
        return error;
    }
    return std::nullopt;
}

// The worker-facing reference for ops that need the Target LLM (disengaged when
// none is configured).
std::optional<std::reference_wrapper<const maintain::TargetLLM>>
llm_ref_for(const EngineHandle &h) {
    std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref;
    if (h.llm.has_value()) {
        llm_ref.emplace(*h.llm);
    }
    return llm_ref;
}

}  // namespace

extern "C" char *setr_engine_create(const char *config_json) noexcept {
    // The WHOLE body sits inside the try: every failure — an unparseable
    // config_json, a shape violation, a build_options type mismatch, an
    // oversized unsigned override (nlohmann get<int64_t> throws out_of_range
    // past INT64_MAX), a config-file error, or an EngineHandle construction
    // failure — returns the ok:false create-error shape. Nothing may cross the
    // extern-C boundary.
    try {
        json doc;
        if (config_json != nullptr) {
            doc = json::parse(config_json);
        }
        if (!doc.is_object()) {
            return dup_string(create_error("engine config: config_json must be an object").dump());
        }

        app::CliOptions opts;
        if (const std::optional<std::string> error = build_options(doc, opts)) {
            return dup_string(create_error(*error).dump());
        }

        // --llm-model / --llm-api-key without --llm-base-url: warn and ignore (the
        // API key is never echoed anywhere). Replicates the old main.cpp warning
        // text without the "setr-mcp-server:" prefix.
        std::vector<std::string> warnings;
        if (opts.llm_base_url.empty() && (!opts.llm_model.empty() || !opts.llm_api_key.empty())) {
            warnings.push_back("--llm-model/--llm-api-key without --llm-base-url are ignored "
                               "(trigger_maintain, build stay disabled)");
        }

        // Config path: the config_file override wins; SETR_CONFIG is the env
        // fallback. An EMPTY env value means "not given"; a given-but-missing/
        // unreadable path fails the boot inside load_config_file.
        const std::filesystem::path config_path =
            opts.config_given ? opts.config_path
                              : std::filesystem::path(env_or_empty("SETR_CONFIG"));

        // Startup config FIRST: CLI/overrides > file > built-in defaults.
        // load_config_file throws on any violation (strict schema,
        // missing/unreadable file) before a heavy dependency is opened.
        app::ServerConfig cfg =
            config_path.empty() ? app::ServerConfig{} : app::load_config_file(config_path);
        apply_cli_overrides(cfg, opts);
        EngineHandle *handle = new EngineHandle(std::move(opts), cfg, warnings);
        return dup_string(json{
            {"ok", true},
            {"handle", std::to_string(reinterpret_cast<std::uintptr_t>(handle))},
            {"warnings",
             warnings}}.dump());
    } catch (const json::parse_error &) {
        // The pinned detail for an unparseable config_json (the one exception
        // whose message is deliberately not surfaced verbatim).
        return dup_string(create_error("engine config: JSON parse error").dump());
    } catch (const std::exception &ex) {
        return dup_string(create_error(ex.what()).dump());
    }
}

extern "C" char *setr_engine_call(void *handle, const char *op, const char *args_json) noexcept {
    if (handle == nullptr || op == nullptr || args_json == nullptr) {
        return dup_string(internal_error().dump());
    }
    auto *h = static_cast<EngineHandle *>(handle);
    json args;
    try {
        args = json::parse(args_json);
    } catch (const json::parse_error &) {
        return dup_string(internal_error().dump());
    }
    if (!args.is_object()) {
        return dup_string(internal_error().dump());
    }

    const std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref =
        llm_ref_for(*h);
    try {
        app::EngineOpResult result;
        const std::string_view name(op);
        if (name == "retrieve") {
            result = app::op_retrieve(h->tree, h->embedder, h->calib, h->cfg.default_budget,
                                      h->mutation_mutex, h->worker.get(), &h->tree_snapshot, args);
        } else if (name == "trigger_maintain") {
            result = app::op_trigger_maintain(
                h->tree, h->embedder, h->tree_store, llm_ref, h->calib, h->cfg.epsilon,
                h->cfg.faithfulness_threshold, h->cfg.max_concurrency, h->cfg.resolution,
                h->cfg.k_neighbors, h->worker.get(), args);
        } else if (name == "insert") {
            result = app::op_insert(h->tree, h->embedder, h->tree_store, h->mutation_mutex,
                                    h->worker.get(), args);
        } else if (name == "build") {
            result = app::op_build(h->tree, h->embedder, h->tree_store, llm_ref, h->mutation_mutex,
                                   h->cfg.epsilon, h->cfg.max_concurrency, h->cfg.resolution,
                                   h->cfg.k_neighbors, h->worker.get(), &h->tree_snapshot, args);
        } else if (name == "stats") {
            result =
                app::op_stats(h->tree, h->mutation_mutex, h->worker.get(), &h->tree_snapshot, args);
        } else if (name == "reset") {
            result =
                app::op_reset(h->tree, h->tree_store, h->mutation_mutex, h->worker.get(), args);
        } else if (name == "setr_switch") {
            result = app::op_setr_switch(h->tree, h->tree_store, h->mutation_mutex, h->worker.get(),
                                         &h->tree_snapshot, args);
        } else {
            // Unknown op name -> internal error (mirrors the old -32603).
            return dup_string(internal_error().dump());
        }
        return dup_string(
            json{{"ok", true}, {"content", result.text}, {"isError", result.is_error}}.dump());
    } catch (const std::invalid_argument &ex) {
        return dup_string(handler_error(ex.what()).dump());
    } catch (const std::runtime_error &ex) {
        return dup_string(handler_error(ex.what()).dump());
    } catch (const std::logic_error &ex) {
        return dup_string(handler_error(ex.what()).dump());
    } catch (const std::exception &) {
        return dup_string(internal_error().dump());
    }
}

extern "C" void setr_engine_destroy(void *handle) noexcept {
    if (handle == nullptr) {
        return;
    }
    auto *h = static_cast<EngineHandle *>(handle);
    // EOF-on-stdin path of the old main(): stop and join the worker before any
    // member teardown; deleting the handle then destroys the remaining members
    // in reverse boot order (the worker's own destructor no-ops on the second
    // stop()). destroy must never throw across the extern-C boundary: stop() is
    // wrapped defensively (it does not throw in practice — no allocations, no
    // user code), and `delete h` cannot throw (every member destructor is
    // noexcept).
    try {
        h->worker->stop();
    } catch (...) {
        // Swallow: destroy stays noexcept regardless of worker state.
    }
    delete h;
}

extern "C" void setr_engine_free(void *p) noexcept {
    std::free(p);
}
