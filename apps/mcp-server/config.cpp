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

// One calibration float: must be a JSON number (JSON has one numeric type, so an
// integer literal like 1 is accepted for a float field) and finite (1e999 parses
// to +inf and must never reach the calibration gates).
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
    // Open + parse at the boundary: any failure is a loud boot error (fail fast).
    std::ifstream in(path);
    if (!in) {
        config_error(path, "cannot open file (missing or unreadable)");
    }
    json doc;
    try {
        in >> doc;
        // Strict trailing-garbage check: `in >> doc` skips leading whitespace and
        // parses one JSON value, but ignores anything after it. A stray token
        // after the object must fail the boot like an unknown key does.
        char trailing = '\0';
        if (in >> trailing) {
            config_error(path, "trailing garbage after JSON value");
        }
    } catch (const json::parse_error &ex) {
        config_error(path, std::string("JSON parse error: ") + ex.what());
    } catch (const json::out_of_range &ex) {
        // nlohmann rejects out-of-double-range numbers (1e999) at parse time
        // instead of storing inf — still a loud boot error (fail fast).
        config_error(path, std::string("JSON number overflow: ") + ex.what());
    }
    if (!doc.is_object()) {
        config_error(path, "top level must be a JSON object");
    }

    // Strict top level: only "calibration", "default_budget",
    // "max_concurrency", and "context_window" are known; a typo
    // must fail the boot, not silently degrade every request.
    for (auto it = doc.begin(); it != doc.end(); ++it) {
        if (it.key() != "calibration" && it.key() != "default_budget" &&
            it.key() != "max_concurrency" && it.key() != "context_window") {
            config_error(path, "unknown key \"" + it.key() + "\"");
        }
    }

    ServerConfig cfg;
    const auto calibration_it = doc.find("calibration");
    if (calibration_it != doc.end()) {
        // Explicitly reject a typed parent instead of silently defaulting it: a
        // non-object "calibration" is a schema violation, not an absent key.
        if (!calibration_it->is_object()) {
            config_error(path, "calibration must be an object");
        }
        for (auto it = calibration_it->begin(); it != calibration_it->end(); ++it) {
            if (it.key() != "beta" && it.key() != "tau" && it.key() != "epsilon" &&
                it.key() != "faithfulness_threshold") {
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
    }

    if (const auto budget_it = doc.find("default_budget"); budget_it != doc.end()) {
        // Integers only (the CLI parse is integer-only too); the range cap mirrors
        // parse_size (main.cpp): 1 <= budget <= size_t max. nlohmann types every
        // non-negative integer (0 included) as number_unsigned — and
        // is_number_integer() matches those too — so the unsigned branch MUST come
        // first: get<std::int64_t>() would wrap 2^63 (valid per the CLI cap) into a
        // negative and reject it with a misleading "at least 1".
        if (budget_it->is_number_unsigned()) {
            const std::uint64_t value = budget_it->get<std::uint64_t>();
            if (value < 1) {
                config_error(path, "default_budget must be at least 1");
            }
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                config_error(path, "default_budget is too large");
            }
            cfg.default_budget = static_cast<std::size_t>(value);
        } else if (budget_it->is_number_integer()) {
            const std::int64_t value = budget_it->get<std::int64_t>();
            if (value < 1) {
                config_error(path, "default_budget must be at least 1");
            }
            cfg.default_budget = static_cast<std::size_t>(value);
        } else {
            config_error(path, "default_budget must be an integer");
        }
    }

    if (const auto concurrency_it = doc.find("max_concurrency"); concurrency_it != doc.end()) {
        // Integers only (the CLI parse is integer-only too); 0 is VALID (auto =
        // up to 256 in-flight calls) so there is no lower bound — negatives and
        // non-integers are rejected. Same unsigned-first dispatch as
        // default_budget: is_number_integer() also matches number_unsigned, so
        // the unsigned branch MUST come first (get<std::int64_t>() would wrap
        // 2^63 into a negative); the only range check is the size_t cap.
        if (concurrency_it->is_number_unsigned()) {
            const std::uint64_t value = concurrency_it->get<std::uint64_t>();
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                config_error(path, "max_concurrency is too large");
            }
            cfg.max_concurrency = static_cast<std::size_t>(value);
        } else if (concurrency_it->is_number_integer()) {
            const std::int64_t value = concurrency_it->get<std::int64_t>();
            if (value < 0) {
                config_error(path, "max_concurrency must be >= 0");
            }
            cfg.max_concurrency = static_cast<std::size_t>(value);
        } else {
            config_error(path, "max_concurrency must be an integer");
        }
    }

    if (const auto window_it = doc.find("context_window"); window_it != doc.end()) {
        // Integers only (the CLI parse is integer-only too); 0 is technically
        // accepted here (a window too small to fit any child fails fast at
        // summarize time) so the only rejections are negatives and
        // non-integers. Same unsigned-first dispatch as max_concurrency:
        // is_number_integer() also matches number_unsigned, so the unsigned
        // branch MUST come first (get<std::int64_t>() would wrap 2^63 into a
        // negative); the only range check is the size_t cap.
        if (window_it->is_number_unsigned()) {
            const std::uint64_t value = window_it->get<std::uint64_t>();
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                config_error(path, "context_window is too large");
            }
            cfg.context_window = static_cast<std::size_t>(value);
        } else if (window_it->is_number_integer()) {
            const std::int64_t value = window_it->get<std::int64_t>();
            if (value < 0) {
                config_error(path, "context_window must be >= 0");
            }
            cfg.context_window = static_cast<std::size_t>(value);
        } else {
            config_error(path, "context_window must be an integer");
        }
    }

    return cfg;
}

void apply_cli_overrides(ServerConfig &cfg, const CliOptions &cli) {
    if (cli.beta.has_value()) {
        cfg.beta = *cli.beta;
    }
    if (cli.tau.has_value()) {
        cfg.tau = *cli.tau;
    }
    if (cli.default_budget.has_value()) {
        cfg.default_budget = *cli.default_budget;
    }
    if (cli.max_concurrency.has_value()) {
        cfg.max_concurrency = *cli.max_concurrency;
    }
    if (cli.context_window.has_value()) {
        cfg.context_window = *cli.context_window;
    }
}

}  // namespace setr::app
