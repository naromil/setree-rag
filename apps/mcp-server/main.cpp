#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "config.hpp"
#include "maintenance_worker.hpp"
#include "mcp_server_tools.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/tree.hpp"
#include "setr/embed/onnx_embedder.hpp"
#include "setr/maintain/openai_compatible_llm.hpp"
#include "setr/mcp/mcp_server.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace app = setr::app;
namespace core = setr::core;
namespace embed = setr::embed;
namespace maintain = setr::maintain;
namespace mcp = setr::mcp;
namespace store = setr::store;

namespace {

struct CliParse {
    app::CliOptions options;
    bool valid{true};
};

void print_usage(std::ostream &out) {
    out << "Usage: setr-mcp-server --db <path> [options]\n"
        << "\n"
        << "Required:\n"
        << "  --db <path>          SQLite database holding the tree (required)\n"
        << "\n"
        << "Options:\n"
        << "  --model <path>       ONNX embedding model (default: env "
           "SETR_ALL_MINILM_MODEL_PATH or the vendored asset)\n"
        << "  --vocab <path>       tokenizer vocab (default: env "
           "SETR_ALL_MINILM_VOCAB_PATH or the vendored asset)\n"
        << "  --llm-base-url <url> OpenAI-compatible chat-completions base URL; enables "
           "(trigger_maintain, build)\n"
        << "  --llm-model <name>   model name sent to the LLM endpoint (default: "
           "endpoint default)\n"
        << "  --llm-api-key <key>  explicit API key override, for non-shell "
           "environments only\n"
        << "                       (default: env SETR_LLM_API_KEY; never echoed "
           "in usage or errors)\n"
        << "  --llm-timeout <s>    whole-request wall-clock transport bound, "
           "seconds\n"
        << "                       (default: 600; a TIME bound, never a SIZE "
           "bound — the\n"
        << "                       algorithm alone truncates size; 0/negative/"
           "non-numeric is an error)\n"
        << "  --beta <float>       capability beta (default: 1.0)\n"
        << "  --tau <float>        capability tau (default: 0.5)\n"
        << "  --default-budget <n> retrieve token budget when the tool omits it "
           "(default: 4096, must be >= 1)\n"
        << "  --max-concurrency <n>\n"
        << "                       build-tree LLM in-flight calls per level "
           "(default: 0 =\n"
        << "                       auto = up to 256; 1 = serial; >= 2 = explicit cap)\n"
        << "  --context-window <n> Target LLM input context-window size in tokens "
           "(default:\n"
        << "                       unbounded = no input truncation; when set, the "
           "summarizer\n"
        << "                       hard-truncates the children texts to fit, ADR-0017 "
           "§8)\n"
        << "  --faithfulness-gamma <f>\n"
        << "                       forgiving cosine exponent gamma in (0,5] "
           "(default: 0.10 via kDefaultFaithfulnessGamma)\n"
        << "  --config <path>      startup config JSON (default: env "
           "SETR_CONFIG; built-in defaults when neither is given)\n"
        << "  --help               show this usage text\n";
}

bool parse_float(std::string_view text, float &out) {
    std::string owned(text);
    char *end = nullptr;
    const float value = std::strtof(owned.c_str(), &end);
    if (end == owned.c_str() || *end != '\0' || !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

bool parse_double(std::string_view text, double &out) {
    std::string owned(text);
    char *end = nullptr;
    const double value = std::strtod(owned.c_str(), &end);
    if (end == owned.c_str() || *end != '\0' || !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

// Parses a decimal size >= min_value (budget and max_concurrency share the
// shape, hence the neutral name; mirrors the benchmark harness's parse_size).
bool parse_size(std::string_view text, std::size_t min_value, std::size_t &out) {
    // Fail fast on a leading sign: strtoull("-1") succeeds as ULLONG_MAX without
    // setting errno, silently becoming the max size instead of a usage error.
    if (text.empty() || text.front() == '-' || text.front() == '+') {
        return false;
    }
    std::string owned(text);
    char *end = nullptr;
    const unsigned long long value = std::strtoull(owned.c_str(), &end, 10);
    if (end == owned.c_str() || *end != '\0') {
        return false;
    }
    const unsigned long long size_max =
        static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max());
    if (value < static_cast<unsigned long long>(min_value) || value > size_max) {
        return false;
    }
    out = static_cast<std::size_t>(value);
    return true;
}

// Parses a positive whole-second count into the Target LLM's timeout type
// (long): --llm-timeout is a wall-clock TRANSPORT bound, so it parses straight
// into the lib's `long timeout_s` at the boundary (Parse, Don't Validate) —
// not through parse_size's size_t, which could overflow long on LP64. Mirrors
// parse_size's fail-fast shape: empty, signed, non-numeric, out-of-range, and
// 0/negative values are all usage errors. The out-of-range cap is LONG_MAX / 1000,
// not LONG_MAX: complete() computes CURLOPT_TIMEOUT_MS = timeout_s * 1000, so a
// larger value would overflow signed long (UB) in that computation.
bool parse_positive_long(std::string_view text, long &out) {
    if (text.empty() || text.front() == '-' || text.front() == '+') {
        return false;
    }
    std::string owned(text);
    char *end = nullptr;
    errno = 0;  // strtoll's ERANGE is the ONLY way an overflow is reported
    const long long value = std::strtoll(owned.c_str(), &end, 10);
    if (end == owned.c_str() || *end != '\0' || errno == ERANGE) {
        return false;
    }
    // The bound that matters for the wire option: LONG_MAX / 1000 (see the
    // contract comment above) is the largest second-count whose millisecond
    // product fits in long; anything above is a usage error at the boundary.
    if (value < 1 || value > std::numeric_limits<long>::max() / 1000) {
        return false;
    }
    out = static_cast<long>(value);
    return true;
}

// The CLI is parsed by hand (no new dependencies). Fail fast: an unknown flag, a
// missing flag value, an invalid number, or a missing --db makes the parse invalid
// (the caller prints usage and exits).
// NOLINTNEXTLINE(modernize-avoid-c-arrays) -- canonical argv parameter (false positive)
CliParse parse_cli(int argc, char *argv[]) {
    CliParse parsed;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help") {
            parsed.options.show_help = true;
            return parsed;
        }
        const auto value_of = [&]() -> std::optional<std::string_view> {
            if (i + 1 >= argc) {
                return std::nullopt;
            }
            // The lambda captures argv by reference; the check misfires on the closure's
            // implicit array-typed member.
            return std::string_view(argv[++i]);  // NOLINT(modernize-avoid-c-arrays)
        };
        if (arg == "--db") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.db_path = std::string(*value);
        } else if (arg == "--model") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.model_path = std::string(*value);
        } else if (arg == "--vocab") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.vocab_path = std::string(*value);
        } else if (arg == "--llm-base-url") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.llm_base_url = std::string(*value);
        } else if (arg == "--llm-model") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.llm_model = std::string(*value);
        } else if (arg == "--llm-api-key") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.llm_api_key = std::string(*value);
        } else if (arg == "--llm-timeout") {
            const std::optional<std::string_view> value = value_of();
            long parsed_timeout = 0;
            if (!value.has_value() || !parse_positive_long(*value, parsed_timeout)) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.llm_timeout_s = parsed_timeout;
        } else if (arg == "--beta") {
            const std::optional<std::string_view> value = value_of();
            float parsed_beta = 0.0F;
            if (!value.has_value() || !parse_float(*value, parsed_beta)) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.beta = parsed_beta;
        } else if (arg == "--tau") {
            const std::optional<std::string_view> value = value_of();
            float parsed_tau = 0.0F;
            if (!value.has_value() || !parse_float(*value, parsed_tau)) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.tau = parsed_tau;
        } else if (arg == "--default-budget") {
            const std::optional<std::string_view> value = value_of();
            std::size_t parsed_budget = 0;
            if (!value.has_value() || !parse_size(*value, /*min_value=*/1, parsed_budget)) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.default_budget = parsed_budget;
        } else if (arg == "--max-concurrency") {
            const std::optional<std::string_view> value = value_of();
            std::size_t parsed_concurrency = 0;
            if (!value.has_value() || !parse_size(*value, /*min_value=*/0, parsed_concurrency)) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.max_concurrency = parsed_concurrency;
        } else if (arg == "--context-window") {
            const std::optional<std::string_view> value = value_of();
            std::size_t parsed_window = 0;
            if (!value.has_value() || !parse_size(*value, /*min_value=*/1, parsed_window)) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.context_window = parsed_window;
        } else if (arg == "--faithfulness-gamma") {
            const std::optional<std::string_view> value = value_of();
            double parsed_gamma = 0.0;
            if (!value.has_value() || !parse_double(*value, parsed_gamma) ||
                !(parsed_gamma > 0.0) || parsed_gamma > setr::core::kFaithfulnessGammaMax) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.faithfulness_gamma = parsed_gamma;
        } else if (arg == "--config") {
            // --config <path> requires a NON-EMPTY value: `--config ""` is a parse
            // error (mirrors --db "" strictness).
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || value->empty()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.config_path = std::string(*value);
            parsed.options.config_given = true;
        } else {
            parsed.valid = false;
            return parsed;
        }
    }
    if (parsed.options.db_path.empty()) {
        parsed.valid = false;
    }
    return parsed;
}

std::string env_or_empty(const char *name) {
    const char *value = std::getenv(name);
    return (value == nullptr) ? std::string() : std::string(value);
}

}  // namespace

int main(int argc, char *argv[]) {
    const CliParse parsed = parse_cli(argc, argv);
    if (parsed.options.show_help) {
        print_usage(std::cout);
        return EXIT_SUCCESS;
    }
    if (!parsed.valid) {
        print_usage(std::cerr);
        return EXIT_FAILURE;
    }
    const app::CliOptions &opts = parsed.options;

    // --llm-model / --llm-api-key without --llm-base-url: warn and ignore (the
    // API key is never echoed anywhere).
    if (opts.llm_base_url.empty() && (!opts.llm_model.empty() || !opts.llm_api_key.empty())) {
        std::fprintf(stderr, "setr-mcp-server: warning: --llm-model/--llm-api-key without "
                             "--llm-base-url are ignored (trigger_maintain, build stay "
                             "disabled)\n");
    }

    // Config path: --config wins; SETR_CONFIG is the env fallback. An EMPTY
    // env value means "not given" (mirrors the SETR_LLM_API_KEY semantics); a
    // given-but-missing/unreadable path fails the boot inside load_config_file.
    const std::filesystem::path config_path =
        opts.config_given ? opts.config_path : std::filesystem::path(env_or_empty("SETR_CONFIG"));

    try {
        // Startup config FIRST (slice B6, ADR-0007 Decision 6): CLI > file >
        // built-in defaults. load_config_file throws on any violation (strict
        // schema, missing/unreadable file) before a heavy dependency is opened.
        app::ServerConfig cfg =
            config_path.empty() ? app::ServerConfig{} : app::load_config_file(config_path);
        apply_cli_overrides(cfg, opts);

        // Guard clauses: every hard dependency must be up before the protocol starts.
        store::SqliteTreeStore tree_store(opts.db_path);  // throws runtime_error if unopenable

        const std::filesystem::path model_path =
            opts.model_path.empty() ? embed::default_all_minilm_model_path() : opts.model_path;
        const std::filesystem::path vocab_path =
            opts.vocab_path.empty() ? embed::default_all_minilm_vocab_path() : opts.vocab_path;
        embed::OnnxEmbedder onnx_embedder(model_path, vocab_path);  // throws if absent

        // The one discriminated catch in the wiring: the pinned "no nodes" message
        // means a fresh database — start with an empty tree and a stderr warning;
        // ANY other exception rethrows (fail fast, no blanket catch).
        core::Tree tree;
        try {
            tree = tree_store.load_tree();
        } catch (const std::runtime_error &ex) {
            if (std::string_view(ex.what()) != store::kEmptyStoreMessage) {
                throw;
            }
            std::fprintf(stderr,
                         "setr-mcp-server: warning: %s — starting with an empty "
                         "tree\n",
                         ex.what());
        }

        const auto [loss_baseline, fidelity_baseline] = tree_store.load_calibration_baselines();
        core::Calibration calib{cfg.beta, cfg.tau, loss_baseline, fidelity_baseline};

        // The Target LLM is OPTIONAL: built only when --llm-base-url is present.
        // The API key is env-first (SETR_LLM_API_KEY); --llm-api-key is an
        // explicit override for non-shell environments only. The transport
        // timeout defaults to kDefaultLlmTimeoutS (600) unless --llm-timeout
        // was given — a WALL-CLOCK bound on one request, never a size bound.
        std::optional<maintain::OpenAiCompatibleLlm> llm;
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
        std::optional<std::reference_wrapper<const maintain::TargetLLM>> llm_ref;
        if (llm.has_value()) {
            llm_ref.emplace(*llm);
        }

        // The in-process maintenance worker (host wiring, phase 1): the sole
        // writer to the tree, running maintenance asynchronously after queued
        // mutations. It is constructed and started here and wired into the tool
        // registrations below (phase 3): the modification tools (trigger_maintain,
        // insert, build, reset) enqueue and ack, and the worker applies them
        // asynchronously. The worker and the tool handlers share `tree_mutex`
        // guarding `tree` + `calib` (phase 2): the worker holds it for the whole
        // drain, the handlers lock it briefly around their reads/writes. The
        // worker takes α₁ (not a frozen MaintainOptions) and rebuilds ε = α₁ ·
        // fidelity_baseline per drain from the current calib (ADR-0006 §2a). The
        // LLM pointer is null when none is configured; in that case the worker
        // applies mutations but never runs a pass.
        std::mutex tree_mutex;
        app::MaintenanceWorker worker(tree, onnx_embedder, llm ? &*llm : nullptr, tree_store, calib,
                                      cfg.alpha_1, cfg.max_concurrency, tree_mutex);
        worker.start();

        mcp::McpServer server(mcp::McpServerInfo{"setr-mcp-server", SETR_VERSION});
        setr::app::register_default_tools(server, tree, onnx_embedder, tree_store, llm_ref, calib,
                                          cfg.default_budget, tree_mutex, cfg.alpha_1,
                                          cfg.max_concurrency, &worker, cfg.faithfulness_gamma);
        setr::app::register_dev_tools(server, tree, tree_store, calib, tree_mutex, &worker);
        mcp::serve_stdio(server, std::cin, std::cout);
        worker.stop();  // EOF on stdin: stop and join the worker before exiting
        return EXIT_SUCCESS;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "setr-mcp-server: fatal: %s\n", ex.what());
        return EXIT_FAILURE;
    }
}
