#pragma once

#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>

namespace setr::app {

// MCP server startup config (ADR-0007 Decision 6, ADR-0006 §1, ADR-0023).
// Minimal static placeholders: beta/tau drive capability (capability.hpp),
// epsilon/faithfulness_threshold gate maintenance (maintenance_pass.hpp),
// budget/concurrency/context_window bound resources, resolution/k_neighbors
// are file-only (no CLI flag) matching MaintainOptions/BuildOptions (1.0/32).
struct ServerConfig {
    float beta{1.0F};  // capability loss-vs-direction weight (ADR-0006 §1)
    std::optional<float> tau{
        std::nullopt};    // per-child capability threshold (nullopt = budget-only)
    float epsilon{1.0F};  // absolute per-child ANGULAR-fidelity floor (no scaling;
                          // default 1.0 ≈ 60°; ‖m̂−ŝ‖ = 2·sin(θ/2))
    int faithfulness_threshold{
        60};                 // re-summarize iff faithfulness < threshold or unknown ([-100,100])
    float resolution{1.0F};  // Leiden modularity gamma (file-only calibration.resolution)
    std::size_t k_neighbors{
        32};  // exact-kNN size (file-only calibration.k_neighbors; mutable config not constant)
    std::size_t default_budget{4096};  // retrieve budget when tool omits it
    std::size_t max_concurrency{0};    // in-flight LLM calls per level (0=auto 256, 1=serial)
    std::size_t context_window{
        std::numeric_limits<std::size_t>::max()};  // Target LLM context window (SIZE_MAX =
                                                   // unbounded)
};
struct CliOptions {
    std::filesystem::path db_path;
    std::filesystem::path model_path;
    std::filesystem::path vocab_path;
    std::string llm_base_url;
    std::string llm_model;
    std::string llm_api_key;
    std::optional<long> llm_timeout_s;
    std::filesystem::path config_path;
    bool config_given{false};
    std::optional<float> beta;
    std::optional<float> tau;
    std::optional<std::size_t> default_budget;
    std::optional<std::size_t> max_concurrency;
    std::optional<std::size_t> context_window;
    bool show_help{false};
};

ServerConfig load_config_file(const std::filesystem::path &path);
void apply_cli_overrides(ServerConfig &cfg, const CliOptions &cli);

}  // namespace setr::app
