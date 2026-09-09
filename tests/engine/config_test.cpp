// Startup config loader tests (slice B6) — the apps/server/native/config.{hpp,cpp}
// seam: load_config_file's fail-fast strict schema and the CLI > file > defaults
// merge (apply_cli_overrides).
//
// Zero-dependency assert harness (mirrors tests/engine/tools_test.cpp and
// tests/maintain/maintenance_pass_test.cpp): CHECK macro + main returning
// failure. The app's seam source (config.cpp) is compiled directly into
// this test (see tests/engine/CMakeLists.txt for the deliberate deviation rationale,
// shared with engine_ops.cpp) and driven against real temp files so the
// missing-file and parse-failure paths exercise genuine filesystem state.
//
// Contract under test (config.hpp): `config file <path>: <detail>` error prefix on
// any violation; unknown keys rejected at the top level AND inside calibration
// (the error names the key); non-object calibration explicitly rejected (never
// silently defaulted); wrong types, non-finite floats, epsilon < 0, and
// default_budget outside [1, size_t max] all fail; everything validates before a
// config is returned.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include <unistd.h>

#include "config.hpp"

namespace app = setr::app;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

constexpr double kTol = 1e-4;

bool floats_close(float a, float b) {
    return std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= kTol;
}

// True iff fn() throws std::runtime_error whose message contains `needle`.
bool throws_with(const std::function<void()> &fn, std::string_view needle) {
    try {
        fn();
    } catch (const std::runtime_error &ex) {
        return std::string_view(ex.what()).find(needle) != std::string_view::npos;
    }
    return false;
}

// A unique temp config file under the system temp dir, holding `content`; removed
// on destruction (mirrors the tools test's TempDb).
struct TempConfigFile {
    std::filesystem::path path;
    explicit TempConfigFile(const std::string &content) {
        const std::string name = "setr_engine_config_test_" +
                                 std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                                 std::to_string(g_serial++) + ".json";
        path = std::filesystem::temp_directory_path() / name;
        std::ofstream out(path);
        out << content;
    }
    ~TempConfigFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    static int g_serial;
};
int TempConfigFile::g_serial = 0;

// -----------------------------------------------------------------------------------
// (a) Loader: file/parse failures
// -----------------------------------------------------------------------------------

void run_missing_file() {
    const std::filesystem::path missing =
        std::filesystem::temp_directory_path() / "setr_mcp_config_missing_does_not_exist.json";
    CHECK(throws_with([&] { (void)app::load_config_file(missing); }, "config file"),
          "a missing file must throw a runtime_error with the prefix", "missing file");
    CHECK(throws_with([&] { (void)app::load_config_file(missing); }, missing.string()),
          "the error must carry the missing path", "missing file");
}

void run_empty_file() {
    TempConfigFile file("");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "config file"),
          "an empty file is not JSON: must throw with the prefix", "empty file");
}

void run_top_level_not_object() {
    TempConfigFile file("[1, 2]");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "object"),
          "a non-object top level must be rejected", "top level array");
    TempConfigFile file2("null");
    CHECK(throws_with([&] { (void)app::load_config_file(file2.path); }, "object"),
          "a JSON null top level must be rejected", "top level null");
}

// -----------------------------------------------------------------------------------
// (b) Loader: valid files -> values
// -----------------------------------------------------------------------------------

void run_defaults_from_empty_object() {
    TempConfigFile file("{}");
    const app::ServerConfig cfg = app::load_config_file(file.path);
    CHECK(floats_close(cfg.beta, 1.0F) && !cfg.tau.has_value() && floats_close(cfg.epsilon, 1.0F) &&
              cfg.default_budget == 4096 && cfg.max_concurrency == 0 &&
              cfg.context_window == std::numeric_limits<std::size_t>::max(),
          "{} must yield the built-in defaults", "empty object");
}

void run_partial_calibration() {
    TempConfigFile file(R"({"calibration": {"tau": 0.7}})");
    const app::ServerConfig cfg = app::load_config_file(file.path);
    CHECK(cfg.tau.has_value() && floats_close(*cfg.tau, 0.7F), "the present tau must be applied",
          "partial calibration");
    CHECK(floats_close(cfg.beta, 1.0F) && floats_close(cfg.epsilon, 1.0F) &&
              cfg.default_budget == 4096 && cfg.max_concurrency == 0 &&
              cfg.context_window == std::numeric_limits<std::size_t>::max(),
          "absent siblings must keep the built-in defaults", "partial calibration");
}

void run_empty_calibration_object() {
    TempConfigFile file(R"({"calibration": {}})");
    const app::ServerConfig cfg = app::load_config_file(file.path);
    CHECK(floats_close(cfg.beta, 1.0F) && !cfg.tau.has_value() && floats_close(cfg.epsilon, 1.0F) &&
              cfg.default_budget == 4096 && cfg.max_concurrency == 0 &&
              cfg.context_window == std::numeric_limits<std::size_t>::max(),
          "an empty calibration object must behave exactly like an absent one",
          "empty calibration");
}

void run_full_file() {
    TempConfigFile file(
        R"({"calibration": {"beta": 2.5, "tau": 0.25, "epsilon": 0.75}, "default_budget": 2048, "max_concurrency": 8, "context_window": 8192})");
    const app::ServerConfig cfg = app::load_config_file(file.path);
    CHECK(floats_close(cfg.beta, 2.5F) && cfg.tau.has_value() && floats_close(*cfg.tau, 0.25F) &&
              floats_close(cfg.epsilon, 0.75F) && cfg.default_budget == 2048 &&
              cfg.max_concurrency == 8 && cfg.context_window == 8192,
          "a full file must set all six fields", "full file");
}

// (b) max_concurrency: every valid value — 0 (auto), 1 (serial), >= 2 (cap) —
// must parse and land in the config exactly.
void run_max_concurrency_values() {
    for (const std::size_t value : {std::size_t{0}, std::size_t{1}, std::size_t{5}}) {
        TempConfigFile file("{\"max_concurrency\": " + std::to_string(value) + "}");
        const app::ServerConfig cfg = app::load_config_file(file.path);
        CHECK(cfg.max_concurrency == value, "a valid max_concurrency must land in the config",
              "mc values");
        CHECK(cfg.default_budget == 4096, "absent siblings must keep the built-in defaults",
              "mc values");
    }
}

// (b) context_window: every valid value must parse and land in the config; the
// default is SIZE_MAX (no truncation).
void run_context_window_values() {
    for (const std::size_t value : {std::size_t{1}, std::size_t{4096}, std::size_t{8192}}) {
        TempConfigFile file("{\"context_window\": " + std::to_string(value) + "}");
        const app::ServerConfig cfg = app::load_config_file(file.path);
        CHECK(cfg.context_window == value, "a valid context_window must land in the config",
              "cw values");
        CHECK(cfg.default_budget == 4096, "absent siblings must keep the built-in defaults",
              "cw values");
    }
}

// -----------------------------------------------------------------------------------
// (c) Loader: strict unknown-key rejection (the error names the key)
// -----------------------------------------------------------------------------------

void run_unknown_top_level_key() {
    TempConfigFile file(R"({"calibratio": {"tau": 0.7}})");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "unknown key"),
          "a typo'd top-level key must be rejected", "unknown top key");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "calibratio"),
          "the error must name the offending key", "unknown top key");
}

void run_unknown_calibration_key() {
    TempConfigFile file(R"({"calibration": {"alpha": 0.5}})");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "unknown key"),
          "an unknown key inside calibration must be rejected", "unknown calib key");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "calibration.alpha"),
          "the error must name the nested key", "unknown calib key");
}

// -----------------------------------------------------------------------------------
// (d) Loader: type and range violations
// -----------------------------------------------------------------------------------

void run_calibration_not_object() {
    TempConfigFile file(R"({"calibration": 5})");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "calibration"),
          "a typed calibration parent must be explicitly rejected (never silently "
          "defaulted)",
          "calibration not object");
}

void run_wrong_type() {
    TempConfigFile file(R"({"calibration": {"beta": "1.0"}})");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "calibration.beta"),
          "a string beta must be rejected as the wrong type", "beta string");
}

void run_nonfinite_float() {
    // 1e999 exceeds the DOUBLE range: nlohmann rejects it at parse time (it never
    // stores inf) — still a loud boot error with the prefix.
    TempConfigFile file(R"({"calibration": {"beta": 1e999}})");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "overflow"),
          "1e999 must be rejected at parse (number overflow)", "non-finite beta");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "config file"),
          "the overflow error must carry the prefix", "non-finite beta");
    // 3.5e38 parses as a double but NARROWS to +inf as a float (FLT_MAX ≈ 3.4e38):
    // the finite guard must catch the non-finite float before it reaches the gates.
    TempConfigFile file2(R"({"calibration": {"tau": 3.5e38}})");
    CHECK(throws_with([&] { (void)app::load_config_file(file2.path); }, "finite"),
          "a double that overflows to float inf must be rejected", "non-finite tau");
}

void run_negative_alpha1() {
    TempConfigFile file(R"({"calibration": {"epsilon": -1.0}})");
    CHECK(throws_with([&] { (void)app::load_config_file(file.path); }, "epsilon"),
          "a negative epsilon (ε ratio) must be rejected", "negative epsilon");
}

void run_budget_violations() {
    TempConfigFile zero(R"({"default_budget": 0})");
    CHECK(throws_with([&] { (void)app::load_config_file(zero.path); }, "at least 1"),
          "budget 0 must be rejected", "budget zero");
    TempConfigFile negative(R"({"default_budget": -5})");
    CHECK(throws_with([&] { (void)app::load_config_file(negative.path); }, "at least 1"),
          "a negative budget must be rejected", "budget negative");
    TempConfigFile fractional(R"({"default_budget": 4096.5})");
    CHECK(throws_with([&] { (void)app::load_config_file(fractional.path); }, "integer"),
          "a fractional budget is not an integer", "budget fractional");
    TempConfigFile stringy(R"({"default_budget": "lots"})");
    CHECK(throws_with([&] { (void)app::load_config_file(stringy.path); }, "integer"),
          "a string budget must be rejected as the wrong type", "budget string");
}

void run_max_concurrency_violations() {
    // Negative is rejected — 0 is the valid lower bound (auto), unlike
    // default_budget's 1.
    TempConfigFile negative(R"({"max_concurrency": -5})");
    CHECK(throws_with([&] { (void)app::load_config_file(negative.path); }, ">= 0"),
          "a negative max_concurrency must be rejected", "mc negative");
    // Non-integers are rejected with the integer error, like default_budget.
    TempConfigFile fractional(R"({"max_concurrency": 4.5})");
    CHECK(throws_with([&] { (void)app::load_config_file(fractional.path); }, "integer"),
          "a fractional max_concurrency is not an integer", "mc fractional");
    TempConfigFile stringy(R"({"max_concurrency": "lots"})");
    CHECK(throws_with([&] { (void)app::load_config_file(stringy.path); }, "integer"),
          "a string max_concurrency must be rejected as the wrong type", "mc string");
    // The strict top-level check must still catch a typo of the NEW key.
    TempConfigFile typo(R"({"max_concurr": 2})");
    CHECK(throws_with([&] { (void)app::load_config_file(typo.path); }, "unknown key"),
          "a typo'd max_concurrency key must still be rejected", "mc typo key");
    CHECK(throws_with([&] { (void)app::load_config_file(typo.path); }, "max_concurr"),
          "the unknown-key error must name the offending key", "mc typo key");
}

void run_context_window_violations() {
    // Negative is rejected (0 is technically accepted; a window too small to fit
    // any child fails fast at summarize time).
    TempConfigFile negative(R"({"context_window": -5})");
    CHECK(throws_with([&] { (void)app::load_config_file(negative.path); }, ">= 0"),
          "a negative context_window must be rejected", "cw negative");
    // Non-integers are rejected with the integer error, like the other sizes.
    TempConfigFile fractional(R"({"context_window": 4096.5})");
    CHECK(throws_with([&] { (void)app::load_config_file(fractional.path); }, "integer"),
          "a fractional context_window is not an integer", "cw fractional");
    TempConfigFile stringy(R"({"context_window": "lots"})");
    CHECK(throws_with([&] { (void)app::load_config_file(stringy.path); }, "integer"),
          "a string context_window must be rejected as the wrong type", "cw string");
    // The strict top-level check must still catch a typo of the NEW key.
    TempConfigFile typo(R"({"context_windw": 2})");
    CHECK(throws_with([&] { (void)app::load_config_file(typo.path); }, "unknown key"),
          "a typo'd context_window key must still be rejected", "cw typo key");
    CHECK(throws_with([&] { (void)app::load_config_file(typo.path); }, "context_windw"),
          "the unknown-key error must name the offending key", "cw typo key");
}

void run_budget_unsigned_range() {
    // Values above INT64_MAX parse as nlohmann number_unsigned — and on 3.12.0
    // is_number_integer() matches them TOO, so the loader must dispatch on
    // is_number_unsigned() first: get<std::int64_t>() would wrap 2^63 (valid per
    // the CLI cap) to a negative and reject it with a misleading "at least 1".
    // The cap mirrors parse_size (main.cpp): accept 1 <= budget <= size_t max.
    TempConfigFile above_int64_max(R"({"default_budget": 9223372036854775808})");
    TempConfigFile at_size_max(R"({"default_budget": 18446744073709551615})");
#if SIZE_MAX > INT64_MAX
    // LP64: both values fit size_t, so both are accepted exactly like the CLI.
    const app::ServerConfig cfg_above = app::load_config_file(above_int64_max.path);
    CHECK(cfg_above.default_budget == 9223372036854775808ULL,
          "2^63 (valid per the CLI cap) must be accepted", "budget above INT64_MAX");
    const app::ServerConfig cfg_max = app::load_config_file(at_size_max.path);
    CHECK(cfg_max.default_budget == std::numeric_limits<std::size_t>::max(),
          "UINT64_MAX (== size_t max on LP64) must be accepted", "budget at SIZE_MAX");
#else
    // 32-bit size_t: both values exceed the cap and must be rejected with the
    // range error, exactly like parse_size rejects them (never "at least 1").
    CHECK(throws_with([&] { (void)app::load_config_file(above_int64_max.path); }, "too large"),
          "2^63 exceeds a 32-bit size_t: rejected like the CLI", "budget above INT64_MAX");
    CHECK(throws_with([&] { (void)app::load_config_file(at_size_max.path); }, "too large"),
          "UINT64_MAX exceeds a 32-bit size_t: rejected like the CLI", "budget at SIZE_MAX");
#endif
}

void run_max_concurrency_unsigned_range() {
    // The max_concurrency branch's unsigned-first dispatch, exercised above
    // INT64_MAX: values above it parse as nlohmann number_unsigned — and on
    // 3.12.0 is_number_integer() matches them TOO, so the loader must dispatch
    // on is_number_unsigned() first: get<std::int64_t>() would wrap 2^63 (valid
    // per the CLI cap) into a negative and reject it with a misleading
    // "must be >= 0". The cap mirrors parse_size (main.cpp): accept
    // 0 <= max_concurrency <= size_t max (0 = auto, the legal lower bound).
    TempConfigFile above_int64_max(R"({"max_concurrency": 9223372036854775808})");
    TempConfigFile at_size_max(R"({"max_concurrency": 18446744073709551615})");
#if SIZE_MAX > INT64_MAX
    // LP64: both values fit size_t, so both are accepted exactly like the CLI.
    const app::ServerConfig cfg_above = app::load_config_file(above_int64_max.path);
    CHECK(cfg_above.max_concurrency == 9223372036854775808ULL,
          "2^63 (valid per the CLI cap) must be accepted", "mc above INT64_MAX");
    const app::ServerConfig cfg_max = app::load_config_file(at_size_max.path);
    CHECK(cfg_max.max_concurrency == std::numeric_limits<std::size_t>::max(),
          "UINT64_MAX (== size_t max on LP64) must be accepted", "mc at SIZE_MAX");
#else
    // 32-bit size_t: both values exceed the cap and must be rejected with the
    // range error, exactly like parse_size rejects them (never "must be >= 0").
    CHECK(throws_with([&] { (void)app::load_config_file(above_int64_max.path); }, "too large"),
          "2^63 exceeds a 32-bit size_t: rejected like the CLI", "mc above INT64_MAX");
    CHECK(throws_with([&] { (void)app::load_config_file(at_size_max.path); }, "too large"),
          "UINT64_MAX exceeds a 32-bit size_t: rejected like the CLI", "mc at SIZE_MAX");
#endif
}

// -----------------------------------------------------------------------------------
// (e) Merge: CLI > file > defaults (apply_cli_overrides)
// -----------------------------------------------------------------------------------

void run_cli_wins_over_file() {
    TempConfigFile file(R"({"calibration": {"tau": 0.7}, "default_budget": 512})");
    app::ServerConfig cfg = app::load_config_file(file.path);
    app::CliOptions cli;
    cli.beta = 2.0F;  // only beta on the CLI
    app::apply_cli_overrides(cfg, cli);
    CHECK(floats_close(cfg.beta, 2.0F), "a CLI-present beta must win over the file",
          "merge cli wins");
    CHECK(cfg.tau.has_value() && floats_close(*cfg.tau, 0.7F),
          "an absent CLI tau must leave the file value", "merge cli wins");
    CHECK(cfg.default_budget == 512, "an absent CLI budget must leave the file value",
          "merge cli wins");
    CHECK(floats_close(cfg.epsilon, 1.0F) && cfg.max_concurrency == 0 &&
              cfg.context_window == std::numeric_limits<std::size_t>::max(),
          "untouched defaults must survive the merge", "merge cli wins");
}

void run_cli_budget_wins_over_file() {
    TempConfigFile file(R"({"calibration": {"beta": 2.5}, "default_budget": 512})");
    app::ServerConfig cfg = app::load_config_file(file.path);
    app::CliOptions cli;
    cli.default_budget = 128;
    app::apply_cli_overrides(cfg, cli);
    CHECK(cfg.default_budget == 128, "a CLI-present budget must win over the file",
          "merge cli budget");
    CHECK(floats_close(cfg.beta, 2.5F), "an absent CLI beta must leave the file value",
          "merge cli budget");
    CHECK(!cfg.tau.has_value() && floats_close(cfg.epsilon, 1.0F),
          "untouched defaults must survive the merge", "merge cli budget");
}

void run_file_only() {
    TempConfigFile file(
        R"({"calibration": {"beta": 2.5, "tau": 0.25, "epsilon": 0.75}, "default_budget": 2048, "max_concurrency": 6, "context_window": 4096})");
    app::ServerConfig cfg = app::load_config_file(file.path);
    app::CliOptions cli;  // no config fields present
    app::apply_cli_overrides(cfg, cli);
    CHECK(floats_close(cfg.beta, 2.5F) && cfg.tau.has_value() && floats_close(*cfg.tau, 0.25F) &&
              floats_close(cfg.epsilon, 0.75F) && cfg.default_budget == 2048 &&
              cfg.max_concurrency == 6 && cfg.context_window == 4096,
          "with no CLI fields the file values must stand", "merge file only");
}

void run_defaults_only() {
    app::ServerConfig cfg;  // built-in defaults
    app::CliOptions cli;    // no file, no CLI fields
    app::apply_cli_overrides(cfg, cli);
    CHECK(floats_close(cfg.beta, 1.0F) && !cfg.tau.has_value() && floats_close(cfg.epsilon, 1.0F) &&
              cfg.default_budget == 4096 && cfg.max_concurrency == 0 &&
              cfg.context_window == std::numeric_limits<std::size_t>::max(),
          "no file and no CLI must yield the built-in defaults", "merge defaults");
}

// (e) max_concurrency merge: CLI > file > defaults — including a PRESENT CLI 0,
// which must beat a file value (0 is a legal auto setting, not "absent").
void run_max_concurrency_merge() {
    TempConfigFile file(R"({"max_concurrency": 4})");
    app::ServerConfig cfg = app::load_config_file(file.path);

    app::CliOptions cli_two;
    cli_two.max_concurrency = 2;
    app::apply_cli_overrides(cfg, cli_two);
    CHECK(cfg.max_concurrency == 2, "a CLI-present cap must win over the file", "merge mc cap");

    app::ServerConfig cfg_zero = app::load_config_file(file.path);
    app::CliOptions cli_zero;
    cli_zero.max_concurrency = 0;  // present: auto, explicitly chosen
    app::apply_cli_overrides(cfg_zero, cli_zero);
    CHECK(cfg_zero.max_concurrency == 0, "a present CLI 0 (auto) must beat the file value",
          "merge mc zero");

    app::ServerConfig cfg_file_only = app::load_config_file(file.path);
    app::CliOptions no_cli;  // absent -> the file value stands
    app::apply_cli_overrides(cfg_file_only, no_cli);
    CHECK(cfg_file_only.max_concurrency == 4,
          "an absent CLI max_concurrency must leave the file value", "merge mc file");
}

// (e) context_window merge: CLI > file > defaults.
void run_context_window_merge() {
    TempConfigFile file(R"({"context_window": 4096})");
    app::ServerConfig cfg = app::load_config_file(file.path);

    app::CliOptions cli;
    cli.context_window = 8192;
    app::apply_cli_overrides(cfg, cli);
    CHECK(cfg.context_window == 8192, "a CLI-present context_window must win over the file",
          "merge cw cli");

    app::ServerConfig cfg_file_only = app::load_config_file(file.path);
    app::CliOptions no_cli;  // absent -> the file value stands
    app::apply_cli_overrides(cfg_file_only, no_cli);
    CHECK(cfg_file_only.context_window == 4096,
          "an absent CLI context_window must leave the file value", "merge cw file");
}

}  // namespace

int main() {
    run_missing_file();
    run_empty_file();
    run_top_level_not_object();

    run_defaults_from_empty_object();
    run_partial_calibration();
    run_empty_calibration_object();
    run_full_file();
    run_max_concurrency_values();
    run_context_window_values();

    run_unknown_top_level_key();
    run_unknown_calibration_key();

    run_calibration_not_object();
    run_wrong_type();
    run_nonfinite_float();
    run_negative_alpha1();
    run_budget_violations();
    run_max_concurrency_violations();
    run_context_window_violations();
    run_budget_unsigned_range();
    run_max_concurrency_unsigned_range();

    run_cli_wins_over_file();
    run_cli_budget_wins_over_file();
    run_max_concurrency_merge();
    run_context_window_merge();
    run_file_only();
    run_defaults_only();

    if (g_failures == 0) {
        std::printf("setr-mcp-config-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-mcp-config-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
