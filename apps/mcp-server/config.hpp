#pragma once

#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>

#include "setr/core/faithfulness.hpp"

namespace setr::app {

// The MCP server's startup configuration (slice B6; ADR-0007 Decision 6, ADR-0006
// §1 + §2a). Scope is deliberately MINIMAL — the static v0 placeholders plus the
// retrieve context-budget default and the build-tree concurrency knob:
//
//   {
//     "calibration": { "beta": 1.0, "tau": 0.5, "alpha_1": 1.0 },  // all optional
//     "default_budget": 4096,                                      // optional
//     "max_concurrency": 0,                                        // optional
//     "context_window": 8192,                                      // optional
//     "faithfulness_gamma": 0.10                                   // optional
//   }
//
// The dynamic baselines (loss_baseline, fidelity_baseline) are NOT config — they
// live in the store's calibration table, refreshed by maintain's refresh at the
// end of build_tree and after a component rebuild in run_maintenance_pass
// (ADR-0007 Decision 6). λ_loss/λ_fid stay locked in MaintainOptions defaults;
// the B5 addition is exactly one key — `resolution` — still rejected by the
// strict schema until slice B5 lands.
//
// Gamma shapes the forgiving cosine faithfulness (faithfulness.hpp): 0.10 is the
// default (93% at cos=0, 99.6% at cos=0.95, >80% for normal nodes).  The
// faithfulness tag in assemble_context uses it; it is the single source of
// truth — core's kDefaultFaithfulnessGamma is the built-in default.
//
// Precedence: CLI flag > config file > built-in default (apply_cli_overrides).
// Strictness: unknown keys fail the boot (top level AND inside calibration — a
// typo must not silently degrade every request); non-finite floats, alpha_1 < 0,
// faithfulness_gamma not in (0,5], and out-of-range budgets are rejected.
// Flag-vs-env empty semantics: `--config ""` is a parse error (mirrors --db),
// while an EMPTY SETR_CONFIG env value means "not given".
struct ServerConfig {
    float beta{1.0F};  // capability loss-vs-direction weight (ADR-0006 §1)
    // Optional per-child capability threshold (ADR-0017 §4, §9). Default nullopt: no
    // quality floor — budget-only stopping.
    std::optional<float> tau{std::nullopt};
    float alpha_1{1.0F};               // ε = α₁ · fidelity_baseline (ADR-0006 §2a)
    std::size_t default_budget{4096};  // retrieve budget when the tool omits it
    // In-flight LLM summarization calls per build level (ADR-0015 §1). 0 = auto =
    // up to 256; 1 = serial (the determinism oracle); >= 2 = an explicit cap.
    std::size_t max_concurrency{0};
    // The Target LLM's input context-window size in tokens (ADR-0017 §8): the
    // summarizer hard-truncates the children TEXTS to fit when their total
    // exceeds it. SIZE_MAX (the default) = unknown/unbounded — no truncation.
    std::size_t context_window{std::numeric_limits<std::size_t>::max()};
    double faithfulness_gamma{
        setr::core::kDefaultFaithfulnessGamma};  // forgiving cosine exponent (0, 5],
                                                 // default 0.10 via kDefaultFaithfulnessGamma
};

// The app's full CLI surface (parse_cli lives in main.cpp; declared here so
// apply_cli_overrides is testable from tests/mcp). beta/tau/default_budget/
// max_concurrency are std::optional: an absent flag must be distinguishable from
// a present one (CLI > file > defaults). config_path is --config; config_given
// marks a present flag (--config "" is a parse error, so a present flag always
// carries a path).
struct CliOptions {
    std::filesystem::path db_path;
    std::filesystem::path model_path;
    std::filesystem::path vocab_path;
    std::string llm_base_url;
    std::string llm_model;
    std::string llm_api_key;  // explicit override of SETR_LLM_API_KEY
    // --llm-timeout: whole-request WALL-CLOCK transport bound for the Target
    // LLM, seconds (OpenAiCompatibleLlm's timeout_s, CURLOPT_TIMEOUT_MS; never
    // a size bound). Absent -> kDefaultLlmTimeoutS (600). std::optional: an
    // absent flag must be distinguishable from a present one.
    std::optional<long> llm_timeout_s;
    std::filesystem::path config_path;
    bool config_given{false};
    std::optional<float> beta;
    std::optional<float> tau;
    std::optional<std::size_t> default_budget;
    std::optional<std::size_t> max_concurrency;  // 0 = auto, 1 = serial, >= 2 = cap
    std::optional<std::size_t> context_window;   // --context-window; absent = SIZE_MAX
    std::optional<double> faithfulness_gamma;    // --faithfulness-gamma; absent = default 0.10 via
                                                 // kDefaultFaithfulnessGamma
    bool show_help{false};
};

// Loads and validates the startup config file. Throws std::runtime_error with a
// "config file <path>: <detail>" prefix on ANY violation: unreadable file, JSON
// parse failure, non-object top level, non-object "calibration", unknown key (top
// level or inside calibration — the error names the key), wrong-typed value,
// non-finite float (1e999 parses to +inf and must not reach the gates),
// alpha_1 < 0, faithfulness_gamma not in (0,5], default_budget < 1 or beyond size_t
// (mirrors the CLI cap), max_concurrency < 0, non-integer, or beyond size_t (0 = auto
// is valid), context_window < 0, non-integer, or beyond size_t (0 is technically
// accepted; a window too small to fit any child fails fast at summarize time).
// Everything is validated BEFORE returning: a partially-valid file never yields a
// partial config.
ServerConfig load_config_file(const std::filesystem::path &path);

// CLI-present fields win over the file/defaults; absent fields are left untouched.
void apply_cli_overrides(ServerConfig &cfg, const CliOptions &cli);

}  // namespace setr::app
