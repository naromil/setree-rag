#include "config.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace setr::app {

namespace {

using nlohmann::json;

[[noreturn]] void config_error(const std::filesystem::path &path, const std::string &detail) {
    throw std::runtime_error("config file " + path.string() + ": " + detail);
}
// One calibration float: JSON has one numeric type so integer literal like 1 is accepted
// for a float field; must be finite (1e999 parses to +inf and must not reach gates).
float read_float(const json &value, const char *key, const std::filesystem::path &path) {
    if (!value.is_number()) {
        config_error(path, std::string(key) + " must be a number");
    }
    const float parsed = value.get<float>();
    if (!std::isfinite(parsed)) {
        config_error(path, std::string(key) + " must be finite");
    }
    return parsed;
}

}  // namespace

ServerConfig load_config_file(const std::filesystem::path &path) {
    // Open + parse at boundary: any failure is loud boot error (fail fast).
    std::ifstream in(path);
    if (!in) {
        config_error(path, "cannot open file (missing or unreadable)");
    }
    json doc;
    try {
        in >> doc;
        // Trailing-garbage check: in >> doc ignores trailing tokens, so stray token must fail boot.
        char trailing = '\0';
        if (in >> trailing) {
            config_error(path, "trailing garbage after JSON value");
        }
    } catch (const json::parse_error &ex) {
        config_error(path, std::string("JSON parse error: ") + ex.what());
    } catch (const json::out_of_range &ex) {
        // nlohmann rejects out-of-double-range (1e999) as out_of_range, not inf — loud boot error.
        config_error(path, std::string("JSON number overflow: ") + ex.what());
    }
    if (!doc.is_object()) {
        config_error(path, "top level must be a JSON object");
    }

    // Strict top level: only calibration/default_budget/max_concurrency/context_window known;
    // typo must fail boot, not silently degrade.
    for (auto it = doc.begin(); it != doc.end(); ++it) {
        if (it.key() != "calibration" && it.key() != "default_budget" &&
            it.key() != "max_concurrency" && it.key() != "context_window") {
            config_error(path, "unknown key \"" + it.key() + "\"");
        }
    }

    ServerConfig cfg;
    const auto calibration_it = doc.find("calibration");
    if (calibration_it != doc.end()) {
        // Typed parent: non-object calibration is schema violation, not absent key.
        if (!calibration_it->is_object()) {
            config_error(path, "calibration must be an object");
        }
        for (auto it = calibration_it->begin(); it != calibration_it->end(); ++it) {
            if (it.key() != "beta" && it.key() != "tau" && it.key() != "epsilon" &&
                it.key() != "faithfulness_threshold" && it.key() != "resolution" &&
                it.key() != "k_neighbors") {
                config_error(path, "unknown key \"calibration." + it.key() + "\"");
            }
        }
        if (const auto beta_it = calibration_it->find("beta"); beta_it != calibration_it->end()) {
            cfg.beta = read_float(*beta_it, "calibration.beta", path);
        }
        if (const auto tau_it = calibration_it->find("tau"); tau_it != calibration_it->end()) {
            cfg.tau = read_float(*tau_it, "calibration.tau", path);
        }
        if (const auto epsilon_it = calibration_it->find("epsilon");
            epsilon_it != calibration_it->end()) {
            cfg.epsilon = read_float(*epsilon_it, "calibration.epsilon", path);
            if (!std::isfinite(cfg.epsilon) || cfg.epsilon < 0.0F) {
                config_error(path, "calibration.epsilon must be >= 0");
            }
        }
        if (const auto thresh_it = calibration_it->find("faithfulness_threshold");
            thresh_it != calibration_it->end()) {
            if (!thresh_it->is_number_integer() && !thresh_it->is_number_unsigned()) {
                config_error(path, "calibration.faithfulness_threshold must be an integer");
            }
            long long raw = 0;
            if (thresh_it->is_number_unsigned()) {
                const auto u = thresh_it->get<std::uint64_t>();
                if (u > 100) {
                    config_error(path, "calibration.faithfulness_threshold must be in [-100,100]");
                }
                raw = static_cast<long long>(u);
            } else {
                raw = thresh_it->get<long long>();
                if (raw < -100 || raw > 100) {
                    config_error(path, "calibration.faithfulness_threshold must be in [-100,100]");
                }
            }
            cfg.faithfulness_threshold = static_cast<int>(raw);
        }
        if (const auto res_it = calibration_it->find("resolution");
            res_it != calibration_it->end()) {
            cfg.resolution = read_float(*res_it, "calibration.resolution", path);
            if (!std::isfinite(cfg.resolution) || cfg.resolution <= 0.0F) {
                config_error(path, "calibration.resolution must be > 0");
            }
        }
        if (const auto kn_it = calibration_it->find("k_neighbors");
            kn_it != calibration_it->end()) {
            // Unsigned-first: is_number_integer() also matches unsigned, so unsigned must be
            // tried first — get<int64_t> would wrap 2^63 (valid) to negative.
            if (kn_it->is_number_unsigned()) {
                const std::uint64_t v = kn_it->get<std::uint64_t>();
                if (v < 1) config_error(path, "calibration.k_neighbors must be >= 1");
                if (v > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                    config_error(path, "calibration.k_neighbors is too large");
                cfg.k_neighbors = static_cast<std::size_t>(v);
            } else if (kn_it->is_number_integer()) {
                const std::int64_t v = kn_it->get<std::int64_t>();
                if (v < 1) config_error(path, "calibration.k_neighbors must be >= 1");
                cfg.k_neighbors = static_cast<std::size_t>(v);
            } else {
                config_error(path, "calibration.k_neighbors must be an integer");
            }
        }
    }
    if (const auto budget_it = doc.find("default_budget"); budget_it != doc.end()) {
        // Unsigned-first: is_number_integer() matches unsigned too, so test unsigned first
        // else 2^63 would wrap to negative and give misleading "at least 1".
        if (budget_it->is_number_unsigned()) {
            const std::uint64_t value = budget_it->get<std::uint64_t>();
            if (value < 1) config_error(path, "default_budget must be at least 1");
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                config_error(path, "default_budget is too large");
            cfg.default_budget = static_cast<std::size_t>(value);
        } else if (budget_it->is_number_integer()) {
            const std::int64_t value = budget_it->get<std::int64_t>();
            if (value < 1) config_error(path, "default_budget must be at least 1");
            cfg.default_budget = static_cast<std::size_t>(value);
        } else {
            config_error(path, "default_budget must be an integer");
        }
    }

    if (const auto concurrency_it = doc.find("max_concurrency"); concurrency_it != doc.end()) {
        // Unsigned-first: same as default_budget — unsigned matches is_number_integer(), so
        // unsigned branch must come first or 2^63 wraps to negative.
        if (concurrency_it->is_number_unsigned()) {
            const std::uint64_t value = concurrency_it->get<std::uint64_t>();
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                config_error(path, "max_concurrency is too large");
            cfg.max_concurrency = static_cast<std::size_t>(value);
        } else if (concurrency_it->is_number_integer()) {
            const std::int64_t value = concurrency_it->get<std::int64_t>();
            if (value < 0) config_error(path, "max_concurrency must be >= 0");
            cfg.max_concurrency = static_cast<std::size_t>(value);
        } else {
            config_error(path, "max_concurrency must be an integer");
        }
    }

    if (const auto window_it = doc.find("context_window"); window_it != doc.end()) {
        // Unsigned-first: same rationale — 2^63 would wrap if signed branch first.
        if (window_it->is_number_unsigned()) {
            const std::uint64_t value = window_it->get<std::uint64_t>();
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                config_error(path, "context_window is too large");
            cfg.context_window = static_cast<std::size_t>(value);
        } else if (window_it->is_number_integer()) {
            const std::int64_t value = window_it->get<std::int64_t>();
            if (value < 0) config_error(path, "context_window must be >= 0");
            cfg.context_window = static_cast<std::size_t>(value);
        } else {
            config_error(path, "context_window must be an integer");
        }
    }

    return cfg;
}

void apply_cli_overrides(ServerConfig &cfg, const CliOptions &cli) {
    // CLI overrides: only beta/tau/default_budget/max_concurrency/context_window are
    // CLI-overridable (CliOptions has optional fields for these). The remaining knobs
    // — epsilon, faithfulness_threshold, resolution, k_neighbors — are file-only
    // (calibration.* in the JSON config) and intentionally have no CLI flag; they
    // default to MaintainOptions/BuildOptions ship defaults (epsilon 1.0,
    // faithfulness 60, resolution 1.0, k_neighbors 32) when absent from the file.
    if (cli.beta.has_value()) cfg.beta = *cli.beta;
    if (cli.tau.has_value()) cfg.tau = *cli.tau;
    if (cli.default_budget.has_value()) cfg.default_budget = *cli.default_budget;
    if (cli.max_concurrency.has_value()) cfg.max_concurrency = *cli.max_concurrency;
    if (cli.context_window.has_value()) cfg.context_window = *cli.context_window;
}

}  // namespace setr::app
