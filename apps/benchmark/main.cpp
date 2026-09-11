// setr-benchmark — the E15 exact-kNN benchmark harness (slice E15). An
// apps-side wiring point (ADR-0007 §4): binds the concrete OnnxEmbedder,
// SqliteTreeStore, and the Target LLM (deterministic StubLlm by default;
// OpenAiCompatibleLlm on --llm-base-url) to core::retrieve/assemble_context and
// maintain::build_tree, then drives the per-size ladder that decides when exact
// kNN becomes HNSW-mandatory (future-work item 15).
//
// No new dependencies: hand-rolled CLI (mcp-server style), std::thread VmRSS
// sampler, CSV via ofstream. Deterministic by construction — the corpus reader,
// the stub drafts, and build_tree's clustering all tie-break toward the lowest
// id, so two runs produce identical tree-shape columns (timings vary).

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "corpus.hpp"
#include "memory_probe.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/context.hpp"
#include "setr/core/query.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/embed/onnx_embedder.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/openai_compatible_llm.hpp"
#include "setr/maintain/summarize_subtree.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"
#include "stub_llm.hpp"

namespace bench = setr::bench;
namespace core = setr::core;
namespace embed = setr::embed;
namespace maintain = setr::maintain;
namespace store = setr::store;

namespace {

constexpr const char *kDefaultCorpusDir = "corpus/eng_news_2025_100K";
constexpr std::size_t kDefaultQueries = 100;
constexpr std::size_t kDefaultRepeat = 30;
constexpr std::size_t kDefaultBudget = 4096;
constexpr std::size_t kDefaultBuildBudgetSec = 600;
constexpr std::size_t kDefaultMemBudgetMib = 12 * 1024;  // 12 GiB; 0 = off
constexpr std::array<std::size_t, 9> kDefaultLadder = {100,   500,   1000,  2000, 5000,
                                                       10000, 12500, 25000, 50000};

struct CliOptions {
    std::filesystem::path corpus_dir{kDefaultCorpusDir};
    std::vector<std::size_t> ladder;
    std::filesystem::path out_dir{"bench-out"};
    bool out_given{false};
    std::size_t queries{kDefaultQueries};
    std::size_t repeat{kDefaultRepeat};
    std::size_t budget{kDefaultBudget};
    std::size_t build_budget_sec{kDefaultBuildBudgetSec};
    std::size_t mem_budget_mib{kDefaultMemBudgetMib};
    std::size_t max_concurrency{0};  // 0 = auto = up to 256 in-flight LLM calls
    std::optional<std::size_t> generate;
    bool smoke{false};
    std::string llm_base_url;
    std::string llm_model;
    std::string llm_api_key;
    bool show_help{false};
};

struct CliParse {
    CliOptions options;
    bool valid{true};
};

void print_usage(std::ostream &out) {
    out << "Usage: setr-benchmark [options]\n"
        << "\n"
        << "Options:\n"
        << "  --corpus-dir <dir>   directory of *.txt corpus files (default: "
           "corpus/eng_news_2025_100K)\n"
        << "  --ladder <csv>       ascending comma-separated rung sizes (default: "
           "100,500,1000,2000,5000,10000,12500,25000,50000)\n"
        << "  --out <dir>          output directory: results.csv + one tree_<n>.db per "
           "rung (default: bench-out)\n"
        << "  --queries <n>        held-out queries per rung (default: 100)\n"
        << "  --repeat <n>         retrieve repeats per query; the first (cold) is "
           "dropped (default: 30)\n"
        << "  --budget <n>         retrieve context budget in tokens (default: 4096)\n"
        << "  --build-budget <s>   build wall-time budget in seconds (default: 600)\n"
        << "  --mem-budget <MiB>   peak-RSS budget in MiB; 0 = off (default: 12288 = "
           "12 GiB)\n"
        << "  --max-concurrency <n>\n"
        << "                       in-flight LLM summarization calls per build level "
           "(default: 0 =\n"
        << "                       auto = up to 256; 1 = serial; >= 2 = explicit cap)\n"
        << "  --generate <n>       write n synthetic sentences to a temp corpus and "
           "benchmark that (smoke/CI)\n"
        << "  --smoke              tiny CI run: ladder 100,200; queries 10; repeat 5; "
           "--generate 300;\n"
        << "                       out = explicit --out or a temp dir, both removed at "
           "exit; an explicit\n"
        << "                       --out must be empty or absent (non-empty is refused, "
           "never\n"
        << "                       deleted); prints reader sanity counts; exits 77 when "
           "the model\n"
        << "                       asset is absent (ctest SKIP)\n"
        << "  --llm-base-url <url> OpenAI-compatible chat-completions base URL; enables "
           "the real LLM\n"
        << "                       instead of the deterministic stub\n"
        << "  --llm-model <name>   model name sent to the LLM endpoint (default: "
           "endpoint default)\n"
        << "  --llm-api-key <key>  explicit API key override, for non-shell "
           "environments only\n"
        << "                       (default: env SETR_LLM_API_KEY; never echoed "
           "in usage or errors)\n"
        << "  --help               show this usage text\n";
}
// Canonical decimal size parser (ADR-0007: apps are wiring points, libs are
// deep modules — the engine consumes sizes as JSON integers, so this app copy
// is the surviving parser).
bool parse_size(std::string_view text, std::size_t min_value, std::size_t &out) {
    // Fail fast on a leading sign: strtoull("-1") succeeds as ULLONG_MAX without
    if (text.empty() || text.front() == '-' || text.front() == '+') {
        return false;
    }
    std::string owned(text);
    char *end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(owned.c_str(), &end, 10);
    if (errno == ERANGE) {
        return false;
    }
    if (end == owned.c_str() || *end != '\0') {
        return false;
    }
    // Dead check on LP64 where size_t == unsigned long long: value > size_max never
    // fires, but kept as documentation of the boundary. Use errno ERANGE above as
    // the real overflow guard (compare with the correct copies above).
    const unsigned long long size_max =
        static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max());
    if (value < static_cast<unsigned long long>(min_value) || value > size_max) {
        return false;
    }
    out = static_cast<std::size_t>(value);
    return true;
}

// Parses a comma-separated ladder into strictly ascending rung sizes (>= 1). The
// ladder is processed ascending by the pipeline and the superlinear n/2, n/4 rule
// depends on it, so a non-ascending ladder is a parse error, not a sort.
bool parse_ladder(std::string_view text, std::vector<std::size_t> &out) {
    std::vector<std::size_t> ladder;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = text.find(',', start);
        const std::string_view token =
            text.substr(start, comma == std::string::npos ? std::string_view::npos : comma - start);
        std::size_t n = 0;
        if (!parse_size(token, 1, n)) {
            return false;
        }
        if (!ladder.empty() && n <= ladder.back()) {
            return false;
        }
        ladder.push_back(n);
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    out = std::move(ladder);
    return true;
}

// The CLI is parsed by hand (no new dependencies), mirroring the mcp-server boot.
// Fail fast: an unknown flag, a missing flag value, an invalid number, or an
// invalid ladder makes the parse invalid (the caller prints usage and exits).
// NOLINTNEXTLINE(modernize-avoid-c-arrays) -- canonical argv parameter (false positive)
CliParse parse_cli(int argc, char *argv[]) {
    CliParse parsed;
    parsed.options.ladder.assign(kDefaultLadder.begin(), kDefaultLadder.end());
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
        if (arg == "--corpus-dir") {
            // Non-empty value required (mirrors --db "" strictness).
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || value->empty()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.corpus_dir = std::string(*value);
        } else if (arg == "--ladder") {
            const std::optional<std::string_view> value = value_of();
            std::vector<std::size_t> ladder;
            if (!value.has_value() || !parse_ladder(*value, ladder)) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.ladder = std::move(ladder);
        } else if (arg == "--out") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || value->empty()) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.out_dir = std::string(*value);
            parsed.options.out_given = true;
        } else if (arg == "--queries") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || !parse_size(*value, 1, parsed.options.queries)) {
                parsed.valid = false;
                return parsed;
            }
        } else if (arg == "--repeat") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || !parse_size(*value, 1, parsed.options.repeat)) {
                parsed.valid = false;
                return parsed;
            }
        } else if (arg == "--budget") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || !parse_size(*value, 1, parsed.options.budget)) {
                parsed.valid = false;
                return parsed;
            }
        } else if (arg == "--build-budget") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || !parse_size(*value, 1, parsed.options.build_budget_sec)) {
                parsed.valid = false;
                return parsed;
            }
        } else if (arg == "--mem-budget") {
            // 0 is legal: the RSS flag is off.
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || !parse_size(*value, 0, parsed.options.mem_budget_mib)) {
                parsed.valid = false;
                return parsed;
            }
        } else if (arg == "--max-concurrency") {
            // 0 is legal: auto = up to 256 in-flight LLM calls per level.
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || !parse_size(*value, 0, parsed.options.max_concurrency)) {
                parsed.valid = false;
                return parsed;
            }
        } else if (arg == "--generate") {
            const std::optional<std::string_view> value = value_of();
            std::size_t count = 0;
            if (!value.has_value() || !parse_size(*value, 1, count)) {
                parsed.valid = false;
                return parsed;
            }
            parsed.options.generate = count;
        } else if (arg == "--smoke") {
            parsed.options.smoke = true;
        } else if (arg == "--llm-base-url") {
            const std::optional<std::string_view> value = value_of();
            if (!value.has_value() || value->empty()) {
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
        } else {
            parsed.valid = false;
            return parsed;
        }
    }
    return parsed;
}

std::string env_or_empty(const char *name) {
    const char *value = std::getenv(name);
    return (value == nullptr) ? std::string() : std::string(value);
}

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

double millis_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// A unique temp directory removed on destruction (RAII): --generate corpora and
// --smoke outputs never leak.
struct TempDir {
    std::filesystem::path path;

    explicit TempDir(const char *prefix) {
        const std::string name = std::string(prefix) + "_" +
                                 std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                                 std::to_string(g_serial++);
        path = std::filesystem::temp_directory_path() / name;
    }
    // Claims an explicit path for cleanup (--smoke --out <dir>): the app
    // creates it, writes the results, and removes it at exit, so the ctest
    // smoke-out never litters the build tree. Fail fast: an existing
    // NON-EMPTY directory would be silently deleted by remove_all at exit —
    // refuse it up front (empty or absent paths proceed).
    explicit TempDir(std::filesystem::path owned) : path(std::move(owned)) {
        std::error_code ec;
        const bool exists = std::filesystem::exists(path, ec);
        if (ec) {
            throw std::runtime_error("cannot inspect " + path.string() + ": " + ec.message());
        }
        if (exists) {
            const bool empty = std::filesystem::is_empty(path, ec);
            if (ec) {
                throw std::runtime_error("cannot inspect " + path.string() + ": " + ec.message());
            }
            if (!empty) {
                throw std::runtime_error(
                    "refusing to own out dir '" + path.string() +
                    "': --smoke deletes its out dir at exit, so an explicit --out "
                    "must be empty or absent");
            }
        }
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    static int g_serial;
};
int TempDir::g_serial = 0;

// Node, leaf, and internal counts come from Tree's maintained counters (size(),
// leaf_count(), internal_count()); the single pass over the arena only computes
// max_arity.
struct ArenaTallies {
    std::size_t nodes{0};
    std::size_t leaves{0};
    std::size_t internal{0};
    std::size_t max_arity{0};
};

ArenaTallies tally_arena(const core::Tree &tree) {
    ArenaTallies tallies;
    tallies.nodes = tree.size();
    tallies.leaves = tree.leaf_count();
    tallies.internal = tree.internal_count();
    for (const core::NodeId id : core::collect_all_ids(tree)) {
        tallies.max_arity = std::max(tallies.max_arity, tree.node(id).child_ids.size());
    }
    return tallies;
}

// One rung's measurements, 1:1 with a results.csv row.
struct RungResult {
    std::size_t n{0};
    double embed_s{0.0};
    double build_s{0.0};
    double total_s{0.0};
    double rss_delta_mb{0.0};
    double peak_rss_mb{0.0};
    std::size_t nodes{0};
    std::size_t leaves{0};
    std::size_t internal{0};
    std::size_t depth{0};
    std::size_t max_arity{0};
    std::size_t llm_calls{0};
    double embed_ms{0.0};
    double retrieve_p50_ms{0.0};
    double retrieve_p99_ms{0.0};
    double retrieve_mean_ms{0.0};
    double query_total_p50_ms{0.0};
    double query_total_p99_ms{0.0};
    double query_total_mean_ms{0.0};
    double context_chars{0.0};
    bool latency_measured{false};
};

// Nearest-rank percentile: the smallest value v such that at least p% of the
// samples are <= v, i.e. sorted[ceil(p/100 · N) − 1]. Deterministic by
// construction (ties are identical values). `sorted` must be ascending.
double percentile(const std::vector<double> &sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const std::size_t n = sorted.size();
    const double rank = std::ceil(p / 100.0 * static_cast<double>(n));
    const std::size_t index = static_cast<std::size_t>(rank) - 1;
    return sorted[std::min(index, n - 1)];
}

double mean_of(const std::vector<double> &samples) {
    if (samples.empty()) {
        return 0.0;
    }
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    return sum / static_cast<double>(samples.size());
}

// UTF-8 code-point count: a code point starts at every byte whose top bits are
// NOT "10" (continuation bytes), so multi-byte characters count once instead of
// once per byte (std::string::size() counts bytes, not characters).
std::size_t utf8_code_point_count(std::string_view text) {
    std::size_t count = 0;
    for (const char ch : text) {
        if ((static_cast<unsigned char>(ch) & 0xC0) != 0x80) {
            ++count;
        }
    }
    return count;
}

// Formats a double with `precision` decimals (machine-info GiB figures, the
// superlinear ratio).
std::string format_double(double value, int precision) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

void write_csv_header(std::ofstream &csv) {
    // retrieve_* and query_total_* carry IDENTICAL values by design:
    // core::retrieve embeds the prompt exactly once internally (query.hpp
    // contract), so the timed retrieve window IS the single-embed query total.
    // Both column sets stay — the schema keeps 20 columns, never dropped — for
    // forward-compat clarity if a host ever injects an explicit embed step.
    csv << "n,embed_s,build_s,total_s,rss_delta_mb,peak_rss_mb,nodes,leaves,internal,"
           "depth,max_arity,llm_calls,embed_ms,retrieve_p50_ms,retrieve_p99_ms,"
           "retrieve_mean_ms,query_total_p50_ms,query_total_p99_ms,query_total_mean_ms,"
           "context_chars\n";
}

// One full rung — the (a)-(g) pipeline of slice E15: cumulative prefix, embed
// pass, build_tree into a fresh per-size store, arena tallies, memory probes,
// latency loop, one CSV row.
RungResult run_rung(std::size_t n, const std::vector<std::string> &corpus,
                    const core::Embedder &embedder, const core::Calibration &calib,
                    const bench::CountingLlm &llm, bench::PeakRssSampler &sampler,
                    const CliOptions &opts, const std::vector<std::string_view> &held_out,
                    std::ofstream &csv) {
    RungResult r;
    r.n = n;

    // Per-rung reset: the sampler's peak is cumulative across rungs, so zero it
    // before this rung's embed + build phases — peak_rss_mb is THIS rung's
    // window peak, not a running max over all rungs.
    sampler.reset_peak();

    // (e) steady-state RSS baseline — BEFORE the embed pass.
    const std::optional<std::size_t> rss_before = bench::try_read_vmrss_kib("rss_delta_mb");

    // (a+b) The first n corpus lines ARE this rung's leaf set (each larger rung
    // reuses the smaller ones' prefix). The embed pass is timed as embed_s; the
    // build below re-embeds its leaves internally (build_tree's contract), so
    // embed_s measures raw embedding throughput, build_s measures the pipeline.
    const auto embed_start = Clock::now();
    for (std::size_t i = 0; i < n; ++i) {
        (void)embedder.embed(corpus[i]);
    }
    const auto embed_end = Clock::now();
    r.embed_s = seconds_between(embed_start, embed_end);

    // (c) maintain::build_tree with ship-default BuildOptions except
    // max_concurrency (--max-concurrency: 0 = auto = up to 256 in-flight LLM
    // summarization calls per level, 1 = serial, >= 2 = explicit cap), persisting
    // into a FRESH per-size store: remove-if-exists first, so a stale tree_<n>.db
    // never leaks into the timings or the arena.
    const std::filesystem::path db_path = opts.out_dir / ("tree_" + std::to_string(n) + ".db");
    std::error_code ec;
    std::filesystem::remove(db_path, ec);
    if (ec) {
        throw std::runtime_error("cannot remove stale store " + db_path.string() + ": " +
                                 ec.message());
    }
    store::SqliteTreeStore tree_store(db_path);  // throws runtime_error if unopenable

    std::vector<maintain::LeafInput> leaves;
    leaves.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        leaves.push_back(maintain::LeafInput{corpus[i]});
    }

    maintain::BuildOptions build_opts;
    build_opts.max_concurrency = opts.max_concurrency;
    const std::size_t calls_before = llm.call_count();
    const auto build_start = Clock::now();
    const maintain::BuildResult build =
        maintain::build_tree(leaves, embedder, llm, tree_store, build_opts);
    const auto build_end = Clock::now();
    r.build_s = seconds_between(build_start, build_end);
    // cppcheck-suppress duplicateExpression -- call_count() is not pure; the delta is real
    r.llm_calls = llm.call_count() - calls_before;

    // (d) tallies via the arena counters: nodes/leaves/internal, root id, subtree
    // depth, max arity.
    const ArenaTallies tallies = tally_arena(build.tree);
    r.nodes = tallies.nodes;
    r.leaves = tallies.leaves;
    r.internal = tallies.internal;
    r.depth = build.tree.node(build.root).subtree_depth;
    r.max_arity = tallies.max_arity;

    // (e) steady-state RSS delta (after build − before embed); the transient
    // peak comes from the sampler. Any read failure already warned by name and
    // excluded the metric (nullopt); the delta then stays 0.
    const std::optional<std::size_t> rss_after = bench::try_read_vmrss_kib("rss_delta_mb");
    if (rss_before.has_value() && rss_after.has_value()) {
        r.rss_delta_mb =
            (static_cast<double>(*rss_after) - static_cast<double>(*rss_before)) / 1024.0;
    }
    r.peak_rss_mb = static_cast<double>(sampler.peak_kib()) / 1024.0;

    // (f) latency loop: embed each held-out query ONCE as a raw-embed-cost
    // probe (timed → embed_ms), then repeat retrieve + assemble_context; the
    // FIRST repeat is dropped as cold. query_total is the timed retrieve window
    // ITSELF: core::retrieve embeds the prompt internally (query.hpp contract),
    // so the window already covers the single-embed budgeted path — adding
    // embed_ms would double-count the embed.
    std::vector<double> retrieve_ms;
    std::vector<double> query_total_ms;
    retrieve_ms.reserve(held_out.size() * opts.repeat);
    query_total_ms.reserve(held_out.size() * opts.repeat);
    double embed_ms_sum = 0.0;
    std::size_t embed_ms_count = 0;
    double context_chars_sum = 0.0;
    std::size_t context_count = 0;
    for (const std::string_view query : held_out) {
        const auto embed_q_start = Clock::now();
        (void)embedder.embed(query);
        const auto embed_q_end = Clock::now();
        const double query_embed_ms = millis_between(embed_q_start, embed_q_end);
        embed_ms_sum += query_embed_ms;
        ++embed_ms_count;

        for (std::size_t repeat = 0; repeat < opts.repeat; ++repeat) {
            const auto query_start = Clock::now();
            const core::TreeCover cut =
                core::retrieve(build.tree, embedder, calib, query, opts.budget);
            const std::string context = core::assemble_context(cut, opts.budget);
            const auto query_end = Clock::now();
            if (repeat == 0) {
                continue;  // cold: the first repeat warms caches, never measured
            }
            const double retrieve_ms_value = millis_between(query_start, query_end);
            retrieve_ms.push_back(retrieve_ms_value);
            // query_total IS the retrieve window: one internal embed + traverse
            // + assemble (query.hpp). Identical values today; kept as a separate
            // series for forward-compat clarity if the window ever gains an
            // explicit embed step.
            query_total_ms.push_back(retrieve_ms_value);
            context_chars_sum += static_cast<double>(utf8_code_point_count(context));
            ++context_count;
        }
    }
    // embed_ms is a raw-embed-cost diagnostic ONLY: retrieve re-embeds the
    // prompt internally (query.hpp), so this probe is not part of query_total
    // (which is the retrieve window itself).
    r.embed_ms = embed_ms_count > 0 ? embed_ms_sum / static_cast<double>(embed_ms_count) : 0.0;
    r.latency_measured = !retrieve_ms.empty();
    if (r.latency_measured) {
        std::vector<double> retrieve_sorted = retrieve_ms;
        std::vector<double> query_sorted = query_total_ms;
        std::sort(retrieve_sorted.begin(), retrieve_sorted.end());
        std::sort(query_sorted.begin(), query_sorted.end());
        r.retrieve_p50_ms = percentile(retrieve_sorted, 50.0);
        r.retrieve_p99_ms = percentile(retrieve_sorted, 99.0);
        r.retrieve_mean_ms = mean_of(retrieve_ms);
        r.query_total_p50_ms = percentile(query_sorted, 50.0);
        r.query_total_p99_ms = percentile(query_sorted, 99.0);
        r.query_total_mean_ms = mean_of(query_total_ms);
        r.context_chars =
            context_count > 0 ? context_chars_sum / static_cast<double>(context_count) : 0.0;
    } else if (opts.repeat == 1) {
        std::fprintf(stderr,
                     "setr-benchmark: note: --repeat 1 leaves no warm repeats — "
                     "latency columns are 0 for n=%zu\n",
                     n);
    }

    const auto rung_end = Clock::now();
    r.total_s = seconds_between(embed_start, rung_end);

    // (g) one CSV row (header written once by the caller). Floats are
    // std::fixed / setprecision(3), set once on the stream in main.
    csv << r.n << ',' << r.embed_s << ',' << r.build_s << ',' << r.total_s << ',' << r.rss_delta_mb
        << ',' << r.peak_rss_mb << ',' << r.nodes << ',' << r.leaves << ',' << r.internal << ','
        << r.depth << ',' << r.max_arity << ',' << r.llm_calls << ',' << r.embed_ms << ','
        << r.retrieve_p50_ms << ',' << r.retrieve_p99_ms << ',' << r.retrieve_mean_ms << ','
        << r.query_total_p50_ms << ',' << r.query_total_p99_ms << ',' << r.query_total_mean_ms
        << ',' << r.context_chars << '\n';
    // Deliberate: flush after EVERY row so a killed run keeps the completed
    // rows (partial-run survival) instead of losing them in the buffer.
    csv.flush();
    return r;
}

// HNSW-mandatory rule (E15): flag a rung when ANY holds:
//   * build_s > --build-budget (the exact-kNN wall-time budget), or
//   * t(n) >= 3.5 · t(n/2) when both n/2 and n/4 are ladder rungs that ran
//     (t = total_s; on the default ladder this is evaluable at n=2000 and
//     n=50000), or
//   * peak_rss_mb > --mem-budget (0 = off).
// The largest unflagged rung is the reported exact-kNN ceiling.
struct HnswFlags {
    bool build_time{false};
    bool superlinear{false};
    bool rss{false};
    double superlinear_ratio{0.0};

    bool flagged() const { return build_time || superlinear || rss; }
};

std::vector<HnswFlags> evaluate_hnsw_flags(const std::vector<RungResult> &rungs,
                                           const CliOptions &opts) {
    constexpr double kSuperlinearFactor = 3.5;
    std::vector<HnswFlags> flags;
    flags.reserve(rungs.size());
    for (const RungResult &rung : rungs) {
        HnswFlags flag;
        flag.build_time = rung.build_s > static_cast<double>(opts.build_budget_sec);

        bool found_half = false;
        bool found_quarter = false;
        double half_total_s = 0.0;
        for (const RungResult &other : rungs) {
            if (other.n == rung.n / 2) {
                half_total_s = other.total_s;
                found_half = true;
            }
            if (other.n == rung.n / 4) {
                found_quarter = true;
            }
        }
        if (found_half && found_quarter && half_total_s > 0.0) {
            flag.superlinear_ratio = rung.total_s / half_total_s;
            flag.superlinear = flag.superlinear_ratio >= kSuperlinearFactor;
        }
        if (opts.mem_budget_mib != 0) {
            flag.rss = rung.peak_rss_mb > static_cast<double>(opts.mem_budget_mib);
        }
        flags.push_back(flag);
    }
    return flags;
}

std::string flag_reasons(const HnswFlags &flags) {
    if (!flags.flagged()) {
        return "-";
    }
    std::string reasons;
    if (flags.build_time) {
        reasons = "build_time";
    }
    if (flags.superlinear) {
        reasons += (reasons.empty() ? std::string() : std::string(", ")) + "superlinear " +
                   format_double(flags.superlinear_ratio, 2) + "x";
    }
    if (flags.rss) {
        reasons += reasons.empty() ? "rss" : ", rss";
    }
    return reasons;
}

// E14 verdict per size: query_total P50 <= 100 ms AND P99 <= 1000 ms -> PASS.
// query_total is the single-embed retrieve window (one internal embed per the
// query.hpp contract), so the verdict covers the full budgeted query path.
const char *e14_verdict(const RungResult &rung) {
    if (!rung.latency_measured) {
        return "n/a";
    }
    return (rung.query_total_p50_ms <= 100.0 && rung.query_total_p99_ms <= 1000.0) ? "PASS"
                                                                                   : "FAIL";
}

void print_rung_table(const std::vector<RungResult> &rungs, const std::vector<HnswFlags> &flags) {
    std::printf("%-8s %9s %9s %9s %9s %10s %10s %8s %8s %6s %9s %8s %8s %8s %8s %-4s %s\n", "rung",
                "embed_s", "ms/sent", "build_s", "total_s", "rss_delta", "peak_rss", "nodes",
                "max_ar", "depth", "llm_calls", "retr_p50", "retr_p99", "q_p50", "q_p99", "e14",
                "flags");
    for (std::size_t i = 0; i < rungs.size(); ++i) {
        const RungResult &r = rungs[i];
        const double ms_per_sentence =
            r.n > 0 ? (r.embed_s * 1000.0) / static_cast<double>(r.n) : 0.0;
        std::printf("%-8zu %9.2f %9.3f %9.2f %9.2f %10.1f %10.1f %8zu %8zu %6zu "
                    "%9zu %8.2f %8.2f %8.2f %8.2f %-4s %s\n",
                    r.n, r.embed_s, ms_per_sentence, r.build_s, r.total_s, r.rss_delta_mb,
                    r.peak_rss_mb, r.nodes, r.max_arity, r.depth, r.llm_calls, r.retrieve_p50_ms,
                    r.retrieve_p99_ms, r.query_total_p50_ms, r.query_total_p99_ms, e14_verdict(r),
                    flag_reasons(flags[i]).c_str());
    }
}

void print_decision(const std::vector<RungResult> &rungs, const std::vector<HnswFlags> &flags,
                    const CliOptions &opts) {
    std::printf("\nHNSW-mandatory decision (build-budget %zu s, mem-budget %zu MiB, "
                "superlinear t(n) >= 3.5 * t(n/2) when n/2 and n/4 are on the ladder):\n",
                opts.build_budget_sec, opts.mem_budget_mib);
    bool any_flag = false;
    for (std::size_t i = 0; i < rungs.size(); ++i) {
        if (flags[i].flagged()) {
            std::printf("  n=%zu: FLAG (%s)\n", rungs[i].n, flag_reasons(flags[i]).c_str());
            any_flag = true;
        }
    }
    if (!any_flag) {
        std::printf("  no rung flagged\n");
    }
    if (rungs.empty()) {
        std::printf("exact-kNN ceiling: none — no rung evaluated\n");
        return;
    }
    std::optional<std::size_t> ceiling;
    for (std::size_t i = 0; i < rungs.size(); ++i) {
        if (!flags[i].flagged()) {
            ceiling = rungs[i].n;
        }
    }
    if (ceiling.has_value()) {
        std::printf("exact-kNN ceiling: n=%zu (largest unflagged rung)\n", *ceiling);
    } else {
        std::printf("exact-kNN ceiling: none — HNSW is mandatory from the smallest "
                    "rung (n=%zu)\n",
                    rungs.front().n);
    }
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
    CliOptions opts = parsed.options;

    try {
        // --smoke: a tiny ladder over an adversarial generated corpus into a
        // temp out, all cleaned up at exit; the ctest smoke target maps the
        // model-absent exit 77 to SKIP so asset-less CI stays green. Inside the
        // try so the owned-path guard's throw lands in the single fatal handler
        // below.
        std::optional<TempDir> smoke_out;
        if (opts.smoke) {
            // Model-absent skip path (ctest SKIP_RETURN_CODE 77; mirrors
            // tests/embed/onnx_smoke.cpp:44-50): OnnxEmbedder's ctor throws when
            // the model is missing — a throw would FAIL the smoke target in
            // asset-less CI instead of SKIPping it. The model path only,
            // matching the canonical pattern (the vocab is vendored; a missing
            // vocab is a real error).
            const std::filesystem::path model_path = embed::default_all_minilm_model_path();
            if (!std::filesystem::exists(model_path)) {
                std::fprintf(stderr,
                             "setr-benchmark: SKIP: model '%s' not present; "
                             "skipping smoke run (fetch with "
                             "scripts/fetch_all_minilm_l6_v2.sh)\n",
                             model_path.c_str());
                return 77;
            }

            opts.ladder.assign({100, 200});
            opts.queries = 10;
            opts.repeat = 5;
            opts.generate = 300;
            if (opts.out_given) {
                // An explicit --out is honored in smoke mode (the ctest target
                // points at ${CMAKE_CURRENT_BINARY_DIR}/smoke-out) and still
                // removed at exit. The owned-path guard throws on a non-empty
                // pre-existing dir — fail fast rather than silently deleting it.
                smoke_out.emplace(opts.out_dir);
            } else {
                smoke_out.emplace("setr_bench_smoke_out");
                opts.out_dir = smoke_out->path;
            }
        }

        // --llm-model / --llm-api-key without --llm-base-url: warn and ignore (the
        // API key is never echoed anywhere; mirrors the mcp-server boot).
        if (opts.llm_base_url.empty() && (!opts.llm_model.empty() || !opts.llm_api_key.empty())) {
            std::fprintf(stderr, "setr-benchmark: warning: --llm-model/--llm-api-key without "
                                 "--llm-base-url are ignored (the deterministic stub stays "
                                 "engaged)\n");
        }

        // --generate: a deterministic synthetic corpus in a temp dir replaces
        // --corpus-dir (smoke/CI; removed at exit). --smoke mixes adversarial
        // line shapes in so the reader sanity pass below has something to chew.
        std::optional<TempDir> generated;
        if (opts.generate.has_value()) {
            generated.emplace("setr_bench_gen");
            bench::generate_synthetic_corpus(*opts.generate, generated->path, opts.smoke);
            opts.corpus_dir = generated->path;
        }
        bench::CorpusReadStats read_stats;
        const std::vector<std::string> corpus = bench::read_corpus(opts.corpus_dir, read_stats);

        const bench::MachineInfo machine = bench::read_machine_info();
        const std::string llm_desc = opts.llm_base_url.empty()
                                         ? std::string("stub (deterministic)")
                                         : "openai-compatible " + opts.llm_base_url;
        std::printf("machine: %s | %u hw threads | %s\n", machine.arch.c_str(), machine.hw_threads,
                    machine.mem_total.c_str());
        std::printf("corpus: %s (%zu lines)\n", opts.corpus_dir.string().c_str(), corpus.size());
        if (opts.smoke) {
            // Reader sanity (Phase 3): the adversarial corpus's fixed shapes
            // (corpus.cpp: every 50th blank, every 97th CRLF, three all-digit
            // "ID<TAB>" prefixes, two embedded tabs) must parse cleanly into
            // eyeballable counts; lines_read = kept + blanks_skipped.
            std::printf("reader sanity: lines_read=%zu blanks_skipped=%zu "
                        "crlf_trimmed=%zu prefixes_stripped=%zu embedded_tabs_kept=%zu\n",
                        read_stats.lines_read, read_stats.blanks_skipped, read_stats.crlf_trimmed,
                        read_stats.prefixes_stripped, read_stats.embedded_tabs_kept);
        }
        std::printf("llm: %s\n", llm_desc.c_str());

        std::error_code ec;
        std::filesystem::create_directories(opts.out_dir, ec);
        if (ec) {
            throw std::runtime_error("cannot create out dir " + opts.out_dir.string() + ": " +
                                     ec.message());
        }

        // Heavy dependencies up before any measurement; the embedder throws if the
        // model/vocab asset is absent.
        embed::OnnxEmbedder embedder(embed::default_all_minilm_model_path(),
                                     embed::default_all_minilm_vocab_path());

        // The Target LLM: OpenAiCompatibleLlm exactly like the engine lib
        // (apps/server/native) when --llm-base-url is given, else the
        // deterministic stub. The API key is
        // env-first (SETR_LLM_API_KEY); --llm-api-key is an explicit override
        // for non-shell environments only. CountingLlm wraps whichever impl is
        // engaged so llm_calls is honest for both.
        std::optional<maintain::OpenAiCompatibleLlm> real_llm;
        if (!opts.llm_base_url.empty()) {
            maintain::OpenAiCompatibleLlmConfig config;
            config.base_url = opts.llm_base_url;
            config.model = opts.llm_model;
            config.api_key =
                opts.llm_api_key.empty() ? env_or_empty("SETR_LLM_API_KEY") : opts.llm_api_key;
            real_llm.emplace(std::move(config));
        }
        // The stub drafts to the ship-default soft output budget
        // (kDefaultSummaryTokenCap), mirroring the summarizer's engagement rule,
        // so the (E4) re-prompt never fires on benchmark builds.
        bench::StubLlm stub_llm(setr::maintain::kDefaultSummaryTokenCap);
        const maintain::TargetLLM &llm_impl =
            real_llm.has_value() ? static_cast<const maintain::TargetLLM &>(*real_llm)
                                 : static_cast<const maintain::TargetLLM &>(stub_llm);
        bench::CountingLlm llm(llm_impl);

        // Ship-default calibration: beta 1.0 with the quality floor OFF (tau is
        // std::nullopt — Calibration's default). The loss/fidelity baselines were
        // retired by ADR-0023 (no loss_baseline normalization), so every rung's
        // cap-DP uses raw per_level_loss.
        const core::Calibration calib;

        std::ofstream csv(opts.out_dir / "results.csv");
        if (!csv) {
            throw std::runtime_error("cannot write " + (opts.out_dir / "results.csv").string());
        }
        // Fixed-format floats for every row: the default formatting loses
        // precision and flips to scientific notation at >= 1e6 (a long
        // build_s or a big context_chars can get there).
        csv << std::fixed << std::setprecision(3);
        write_csv_header(csv);

        // Held-out query pool: the next --queries corpus lines beyond the last
        // built size (the ladder max when the corpus is big enough) — the SAME
        // pool for every rung, so the E14 latency verdicts are comparable.
        std::size_t last_built = 0;
        for (const std::size_t n : opts.ladder) {
            if (n <= corpus.size()) {
                last_built = n;
            } else {
                break;
            }
        }
        const std::size_t pool_size = std::min(opts.queries, corpus.size() - last_built);
        if (pool_size == 0) {
            std::fprintf(stderr, "setr-benchmark: note: no held-out lines beyond the last "
                                 "built size — latency columns will be 0\n");
        }
        std::vector<std::string_view> held_out;
        held_out.reserve(pool_size);
        for (std::size_t i = 0; i < pool_size; ++i) {
            held_out.push_back(corpus[last_built + i]);
        }

        // The sampler is active during the embed + build phases of every rung and
        // joined after the loop.
        bench::PeakRssSampler sampler;

        std::vector<RungResult> rungs;
        for (const std::size_t n : opts.ladder) {
            if (n > corpus.size()) {
                std::fprintf(stderr,
                             "setr-benchmark: note: corpus has %zu lines; ladder "
                             "rung %zu exceeds it — stopping\n",
                             corpus.size(), n);
                break;
            }
            rungs.push_back(
                run_rung(n, corpus, embedder, calib, llm, sampler, opts, held_out, csv));
        }
        sampler.stop();

        const std::vector<HnswFlags> flags = evaluate_hnsw_flags(rungs, opts);
        print_rung_table(rungs, flags);
        print_decision(rungs, flags, opts);
        return EXIT_SUCCESS;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "setr-benchmark: fatal: %s\n", ex.what());
        return EXIT_FAILURE;
    }
}
