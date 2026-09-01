// bench-insert — insertion-only HIT incremental benchmark (no LLM)
// Measures setr HIT-style incremental path: insert_leaf + incremental_rebuild
// for N insertions, without any TargetLLM. Mirrors benchmark harness style but
// insertion-centric: cumulative inserts, per-insert timing, batch baseline, and
// G1 patch_knn_graph microbench. Deterministic (Tie → lowest id).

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
#include <unistd.h>
#include <utility>
#include <vector>

#include "corpus.hpp"
#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/hierarchy_state.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_walk.hpp"
#include "setr/embed/onnx_embedder.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/incremental_rebuild.hpp"
#include "setr/maintain/insert_leaf.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "stub_llm.hpp"

namespace bench = setr::bench;
namespace core = setr::core;
namespace embed = setr::embed;
namespace maintain = setr::maintain;

namespace {

constexpr const char *kDefaultCorpusDir = "corpus/eng_news_2025_100K";
constexpr std::size_t kDefaultN = 2000;

struct CliOptions {
    std::filesystem::path corpus_dir{kDefaultCorpusDir};
    std::size_t n{kDefaultN};
    std::filesystem::path out_dir{"bench-out-insert"};
    bool out_given{false};
    std::optional<std::size_t> generate;
    std::size_t rebuild_interval{1};  // 0=once at end, 1=each insert
    std::size_t k_neighbors{32};
    float resolution{1.0F};
    bool batch_baseline{true};
    bool patch_microbench{true};
    bool show_help{false};
    bool descent_placement{false};
};

void print_usage(std::ostream &out) {
    out << "Usage: setr-bench-insert [options]\n"
        << "\n"
        << "Insertion-only HIT benchmark (no LLM): N inserts via insert_leaf +\n"
        << "incremental_rebuild, timed per insert. By default rebuild after each\n"
        << "insert (interval=1) and a batch build_tree baseline is also timed.\n"
        << "\n"
        << "Options:\n"
        << "  --corpus-dir <dir>        corpus dir (default: corpus/eng_news_2025_100K)\n"
        << "  --n <n>                   number of insertions (default: 2000)\n"
        << "  --out <dir>               output dir for CSVs (default: bench-out-insert)\n"
        << "  --generate <n>            use synthetic corpus of n sentences (temp dir)\n"
        << "  --rebuild-interval <n>    0=once at end, 1=each insert, N=every N (default: 1)\n"
        << "  --k-neighbors <k>         kNN k (default: 32)\n"
        << "  --resolution <f>          Leiden gamma (default: 1.0)\n"
        << "  --descent-placement       greedy centroid descent placement (experimental)\n"
        << "  --no-batch                skip batch baseline\n"
        << "  --no-patch-bench          skip patch_knn_graph microbench\n"
        << "  --help                    show this text\n";
}

bool parse_size(std::string_view text, std::size_t min_value, std::size_t &out) {
    if (text.empty() || text.front() == '-' || text.front() == '+') return false;
    std::string owned(text);
    char *end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(owned.c_str(), &end, 10);
    if (errno == ERANGE) return false;
    if (end == owned.c_str() || *end != '\0') return false;
    const unsigned long long sm =
        static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max());
    if (v < static_cast<unsigned long long>(min_value) || v > sm) return false;
    out = static_cast<std::size_t>(v);
    return true;
}
bool parse_float(std::string_view text, float min_value, float &out) {
    if (text.empty()) return false;
    std::string owned(text);
    char *end = nullptr;
    errno = 0;
    float v = std::strtof(owned.c_str(), &end);
    if (errno == ERANGE) return false;
    if (end == owned.c_str() || *end != '\0') return false;
    if (!(v >= min_value) || !std::isfinite(v)) return false;
    out = v;
    return true;
}

struct CliParse {
    CliOptions opts;
    bool valid{true};
};

CliParse parse_cli(int argc, char *argv[]) {
    CliParse p;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--help") {
            p.opts.show_help = true;
            return p;
        }
        auto value_of = [&]() -> std::optional<std::string_view> {
            if (i + 1 >= argc) return std::nullopt;
            return std::string_view(argv[++i]);
        };
        if (arg == "--corpus-dir") {
            auto v = value_of();
            if (!v || v->empty()) {
                p.valid = false;
                return p;
            }
            p.opts.corpus_dir = std::string(*v);
        } else if (arg == "--n") {
            auto v = value_of();
            std::size_t n = 0;
            if (!v || !parse_size(*v, 1, n)) {
                p.valid = false;
                return p;
            }
            p.opts.n = n;
        } else if (arg == "--out") {
            auto v = value_of();
            if (!v || v->empty()) {
                p.valid = false;
                return p;
            }
            p.opts.out_dir = std::string(*v);
            p.opts.out_given = true;
        } else if (arg == "--generate") {
            auto v = value_of();
            std::size_t c = 0;
            if (!v || !parse_size(*v, 1, c)) {
                p.valid = false;
                return p;
            }
            p.opts.generate = c;
        } else if (arg == "--rebuild-interval") {
            auto v = value_of();
            std::size_t r = 0;
            if (!v || !parse_size(*v, 0, r)) {
                p.valid = false;
                return p;
            }
            p.opts.rebuild_interval = r;
        } else if (arg == "--k-neighbors") {
            auto v = value_of();
            std::size_t k = 0;
            if (!v || !parse_size(*v, 1, k)) {
                p.valid = false;
                return p;
            }
            p.opts.k_neighbors = k;
        } else if (arg == "--resolution") {
            auto v = value_of();
            float f = 0;
            if (!v || !parse_float(*v, 0.0001F, f)) {
                p.valid = false;
                return p;
            }
            p.opts.resolution = f;
        } else if (arg == "--descent-placement") {
            p.opts.descent_placement = true;
        } else if (arg == "--no-batch") {
            p.opts.batch_baseline = false;
        } else if (arg == "--no-patch-bench") {
            p.opts.patch_microbench = false;
        } else {
            p.valid = false;
            return p;
        }
    }
    return p;
}

using Clock = std::chrono::steady_clock;

struct ReachableStats {
    std::size_t nodes{0};
    std::size_t leaves{0};
    std::size_t internal{0};
    std::size_t max_arity{0};
};

// Tally only nodes reachable from the root; the arena is append-only and
// incremental rebuilds leave orphaned internal nodes behind, so
// tree.size()/leaf_count()/internal_count() and raw id scans overcount.
ReachableStats reachable_stats(const core::Tree &tree) {
    ReachableStats s;
    for (core::NodeId id : core::collect_all_ids(tree)) {
        const core::Node &n = tree.node(id);
        ++s.nodes;
        if (n.is_leaf) {
            ++s.leaves;
        } else {
            ++s.internal;
        }
        s.max_arity = std::max(s.max_arity, n.child_ids.size());
    }
    return s;
}
double s_between(Clock::time_point s, Clock::time_point e) {
    return std::chrono::duration<double>(e - s).count();
}
double ms_between(Clock::time_point s, Clock::time_point e) {
    return std::chrono::duration<double, std::milli>(e - s).count();
}

struct NullStore final : public core::TreeStore {
    void save_tree(const core::Tree &) override {}
    core::Tree load_tree() const override {
        throw std::runtime_error("NullStore::load_tree: empty");
    }
};

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char *prefix) {
        static int g = 0;
        std::string name =
            std::string(prefix) + "_" + std::to_string(getpid()) + "_" + std::to_string(g++);
        path = std::filesystem::temp_directory_path() / name;
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

double percentile_sorted(const std::vector<double> &sorted, double p) {
    if (sorted.empty()) return 0.0;
    double rank = std::ceil(p / 100.0 * static_cast<double>(sorted.size()));
    std::size_t idx = static_cast<std::size_t>(rank) - 1;
    if (idx >= sorted.size()) idx = sorted.size() - 1;
    return sorted[idx];
}
double mean_of(const std::vector<double> &v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

struct InsertRow {
    std::size_t iter{0};
    std::size_t n{0};
    double insert_ms{0.0};
    double rebuild_ms{0.0};
    double total_ms{0.0};
    std::size_t nodes{0};
    std::size_t leaves{0};
    std::size_t internal{0};
    std::size_t depth{0};
    std::size_t max_arity{0};
    std::size_t levels_rebuilt{0};
    std::size_t parents_created{0};
    std::size_t wrappers_created{0};
    std::size_t empty_nodes{0};
    std::size_t reused_nodes{0};
};

}  // namespace

int main(int argc, char *argv[]) {
    CliParse parsed = parse_cli(argc, argv);
    if (parsed.opts.show_help) {
        print_usage(std::cout);
        return EXIT_SUCCESS;
    }
    if (!parsed.valid) {
        print_usage(std::cerr);
        return EXIT_FAILURE;
    }
    CliOptions opts = parsed.opts;

    try {
        std::optional<TempDir> gen_dir;
        if (opts.generate.has_value()) {
            gen_dir.emplace("setr_bench_insert_gen");
            bench::generate_synthetic_corpus(*opts.generate, gen_dir->path, false);
            opts.corpus_dir = gen_dir->path;
        }

        bench::CorpusReadStats stats;
        std::vector<std::string> corpus = bench::read_corpus(opts.corpus_dir, stats);
        if (corpus.empty()) throw std::runtime_error("corpus empty: " + opts.corpus_dir.string());
        // If n > corpus size, wrap around or repeat deterministically
        // For benchmark we need exactly n assertions; if corpus smaller, cycle.
        std::vector<std::string> assertions;
        assertions.reserve(opts.n);
        for (std::size_t i = 0; i < opts.n; ++i) {
            assertions.push_back(corpus[i % corpus.size()]);
        }

        std::printf("corpus: %s (%zu lines, using %zu assertions, blanks_skipped=%zu)\n",
                    opts.corpus_dir.string().c_str(), corpus.size(), assertions.size(),
                    stats.blanks_skipped);
        std::printf(
            "config: n=%zu rebuild_interval=%zu k=%zu resolution=%.3f batch=%s descent=%s\n",
            opts.n, opts.rebuild_interval, opts.k_neighbors, opts.resolution,
            opts.batch_baseline ? "yes" : "no", opts.descent_placement ? "yes" : "no");

        const std::filesystem::path model_path = embed::default_all_minilm_model_path();
        const std::filesystem::path vocab_path = embed::default_all_minilm_vocab_path();
        if (!std::filesystem::exists(model_path)) {
            std::fprintf(stderr,
                         "setr-bench-insert: model '%s' missing (fetch with "
                         "scripts/fetch_all_minilm_l6_v2.sh)\n",
                         model_path.c_str());
            return EXIT_FAILURE;
        }
        embed::OnnxEmbedder embedder(model_path, vocab_path);
        const std::size_t d_emb = embedder.dim();
        std::printf("embedder: dim=%zu model=%s\n", d_emb, model_path.c_str());

        // Out dir
        std::error_code ec;
        std::filesystem::create_directories(opts.out_dir, ec);
        if (ec)
            throw std::runtime_error("cannot create out dir " + opts.out_dir.string() + ": " +
                                     ec.message());

        NullStore store;
        core::Tree tree;
        core::HierarchyState hierarchy;
        maintain::MaintainOptions mopts;
        mopts.k_neighbors = opts.k_neighbors;
        mopts.resolution = opts.resolution;

        std::vector<InsertRow> rows;
        rows.reserve(opts.n);
        std::vector<double> insert_mss;
        std::vector<double> rebuild_mss;
        std::vector<double> total_mss;
        insert_mss.reserve(opts.n);
        rebuild_mss.reserve(opts.n);
        total_mss.reserve(opts.n);

        double total_insert_s = 0.0;
        double total_rebuild_s = 0.0;
        auto bench_start = Clock::now();

        // Optional: warm embed one to prime ONNX
        (void)embedder.embed(assertions[0]);

        for (std::size_t i = 0; i < opts.n; ++i) {
            const std::string &text = assertions[i];
            auto t0 = Clock::now();
            maintain::InsertResult ir =
                maintain::insert_leaf(tree, embedder, store, text,
                                      maintain::InsertOptions{.descent = opts.descent_placement});
            (void)ir;
            auto t1 = Clock::now();
            double insert_ms = ms_between(t0, t1);
            total_insert_s += s_between(t0, t1);

            double rebuild_ms = 0.0;
            std::size_t levels_rebuilt = 0, parents_created = 0, wrappers = 0, empty_cnt = 0,
                        reused = 0;
            bool do_rebuild = false;
            if (opts.rebuild_interval == 0)
                do_rebuild = false;
            else if (opts.rebuild_interval == 1)
                do_rebuild = true;
            else
                do_rebuild = ((i + 1) % opts.rebuild_interval == 0);

            if (do_rebuild) {
                auto r0 = Clock::now();
                maintain::IncrementalRebuildResult r =
                    maintain::incremental_rebuild(tree, hierarchy, embedder, mopts, d_emb);
                // incremental_rebuild recomputes fidelity internally and sets
                // subtree_depth at parent creation — no separate DP/depth pass
                // in the timed region (ADR-0023 structural-gap closure).
                auto r1 = Clock::now();
                rebuild_ms = ms_between(r0, r1);
                total_rebuild_s += s_between(r0, r1);
                levels_rebuilt = r.levels_rebuilt;
                parents_created = r.parents_created;
                wrappers = r.wrappers_created;
                empty_cnt = r.empty_nodes;
                reused = r.reused_nodes;
            }

            // Tallies (reachable-only; arena may hold orphaned internals)
            ReachableStats rs = reachable_stats(tree);
            std::size_t depth = 0;
            if (!tree.empty()) depth = tree.node(tree.root()).subtree_depth;

            double total_ms = insert_ms + rebuild_ms;
            InsertRow row;
            row.iter = i + 1;
            row.n = i + 1;
            row.insert_ms = insert_ms;
            row.rebuild_ms = rebuild_ms;
            row.total_ms = total_ms;
            row.nodes = rs.nodes;
            row.leaves = rs.leaves;
            row.internal = rs.internal;
            row.depth = depth;
            row.max_arity = rs.max_arity;
            row.levels_rebuilt = levels_rebuilt;
            row.parents_created = parents_created;
            row.wrappers_created = wrappers;
            row.empty_nodes = empty_cnt;
            row.reused_nodes = reused;
            rows.push_back(row);
            insert_mss.push_back(insert_ms);
            rebuild_mss.push_back(rebuild_ms);
            total_mss.push_back(total_ms);

            if ((i + 1) % 100 == 0 || i + 1 == opts.n) {
                std::printf("[%-4zu/%zu] insert %.2f ms rebuild %.2f ms total %.2f ms | nodes %zu "
                            "depth %zu max_ar %zu (rebuilt %zu parents %zu empty %zu reused %zu)\n",
                            i + 1, opts.n, insert_ms, rebuild_ms, total_ms, row.nodes, row.depth,
                            row.max_arity, levels_rebuilt, parents_created, empty_cnt, reused);
                std::fflush(stdout);
            }
        }

        // If interval 0, do one final rebuild
        double final_rebuild_ms = 0.0;
        maintain::IncrementalRebuildResult final_res;
        if (opts.rebuild_interval == 0) {
            auto r0 = Clock::now();
            final_res = maintain::incremental_rebuild(tree, hierarchy, embedder, mopts, d_emb);
            auto r1 = Clock::now();
            final_rebuild_ms = ms_between(r0, r1);
            total_rebuild_s += s_between(r0, r1);
            std::printf("final incremental_rebuild (once after %zu inserts): %.2f ms (levels %zu "
                        "parents %zu empty %zu reused %zu)\n",
                        opts.n, final_rebuild_ms, final_res.levels_rebuilt,
                        final_res.parents_created, final_res.empty_nodes, final_res.reused_nodes);
        }

        auto bench_end = Clock::now();
        double bench_s = s_between(bench_start, bench_end);

        // Summary stats
        std::vector<double> ins_sorted = insert_mss;
        std::vector<double> reb_sorted = rebuild_mss;
        std::vector<double> tot_sorted = total_mss;
        std::sort(ins_sorted.begin(), ins_sorted.end());
        std::sort(reb_sorted.begin(), reb_sorted.end());
        std::sort(tot_sorted.begin(), tot_sorted.end());

        std::printf("\n=== Insertion benchmark summary (HIT incremental, no LLM) ===\n");
        std::printf("n=%zu interval=%zu k=%zu res=%.2f\n", opts.n, opts.rebuild_interval,
                    opts.k_neighbors, opts.resolution);
        std::printf("wall total %.2f s (insert %.2f s, rebuild %.2f s)\n", bench_s, total_insert_s,
                    total_rebuild_s);
        std::printf("insert_ms: p50 %.3f p99 %.3f mean %.3f min %.3f max %.3f\n",
                    percentile_sorted(ins_sorted, 50), percentile_sorted(ins_sorted, 99),
                    mean_of(insert_mss), ins_sorted.front(), ins_sorted.back());
        if (opts.rebuild_interval != 0) {
            // filter non-zero rebuilds for p stats? report all including zeros
            std::vector<double> reb_nz;
            for (double v : rebuild_mss)
                if (v > 1e-9) reb_nz.push_back(v);
            std::sort(reb_nz.begin(), reb_nz.end());
            if (!reb_nz.empty()) {
                std::printf(
                    "rebuild_ms: p50 %.3f p99 %.3f mean %.3f min %.3f max %.3f (count %zu)\n",
                    percentile_sorted(reb_nz, 50), percentile_sorted(reb_nz, 99), mean_of(reb_nz),
                    reb_nz.front(), reb_nz.back(), reb_nz.size());
            } else {
                std::printf("rebuild_ms: all zero (interval 0, only final)\n");
            }
        } else {
            std::printf("rebuild_ms: final once %.3f ms\n", final_rebuild_ms);
        }
        std::printf("total_ms per iter: p50 %.3f p99 %.3f mean %.3f min %.3f max %.3f\n",
                    percentile_sorted(tot_sorted, 50), percentile_sorted(tot_sorted, 99),
                    mean_of(total_mss), tot_sorted.front(), tot_sorted.back());
        std::printf("throughput: %.1f inserts/s (%.2f ms/insert avg wall)\n",
                    static_cast<double>(opts.n) / bench_s,
                    (bench_s * 1000.0) / static_cast<double>(opts.n));
        if (opts.rebuild_interval != 0) {
            double avg_rebuild = mean_of(rebuild_mss);
            std::printf("amortized: insert %.3f ms + rebuild %.3f ms = %.3f ms/op\n",
                        mean_of(insert_mss), avg_rebuild, mean_of(total_mss));
        }

        // Final tree shape
        {
            ReachableStats rs = reachable_stats(tree);
            std::printf(
                "final tree: nodes %zu leaves %zu internal %zu depth %zu max_arity %zu "
                "hierarchy_levels %zu arena %zu\n",
                rs.nodes, rs.leaves, rs.internal,
                static_cast<std::size_t>(tree.empty() ? 0u : tree.node(tree.root()).subtree_depth),
                rs.max_arity, hierarchy.levels.size(), tree.size());
        }

        // CSV
        {
            std::ofstream csv(opts.out_dir / "insert_bench.csv");
            if (!csv) throw std::runtime_error("cannot write csv");
            csv << "iter,n,insert_ms,rebuild_ms,total_ms,nodes,leaves,internal,depth,max_arity,"
                   "levels_rebuilt,parents_created,wrappers_created,empty_nodes,reused_nodes\n";
            csv << std::fixed << std::setprecision(3);
            for (auto &r : rows) {
                csv << r.iter << ',' << r.n << ',' << r.insert_ms << ',' << r.rebuild_ms << ','
                    << r.total_ms << ',' << r.nodes << ',' << r.leaves << ',' << r.internal << ','
                    << r.depth << ',' << r.max_arity << ',' << r.levels_rebuilt << ','
                    << r.parents_created << ',' << r.wrappers_created << ',' << r.empty_nodes << ','
                    << r.reused_nodes << "\n";
            }
            std::printf("CSV: %s\n", (opts.out_dir / "insert_bench.csv").string().c_str());
        }

        // Batch baseline
        double batch_s = 0.0;
        if (opts.batch_baseline) {
            bench::StubLlm stub;
            core::Tree btree;
            // use a fresh Sqlite memory-equivalent? Use NullStore via TreeStore abstract for
            // build_tree. build_tree wants TreeStore; we give NullStore to avoid I/O.
            NullStore bstore;
            std::vector<maintain::LeafInput> leaves;
            leaves.reserve(opts.n);
            for (auto &a : assertions)
                leaves.push_back({a});
            maintain::BuildOptions bopts;
            bopts.k_neighbors = opts.k_neighbors;
            bopts.resolution = opts.resolution;
            bopts.max_concurrency = 1;
            auto t0 = Clock::now();
            maintain::BuildResult br = maintain::build_tree(leaves, embedder, stub, bstore, bopts);
            auto t1 = Clock::now();
            batch_s = s_between(t0, t1);
            std::size_t max_ar = 0;
            for (const core::NodeId id : core::collect_all_ids(br.tree))
                max_ar = std::max(max_ar, br.tree.node(id).child_ids.size());
            std::printf("\nBatch baseline build_tree (StubLlm, k=%zu): %.2f s, nodes %zu depth %zu "
                        "max_ar %zu\n",
                        opts.k_neighbors, batch_s, br.tree.size(),
                        static_cast<std::size_t>(br.tree.node(br.root).subtree_depth), max_ar);
            double speedup = batch_s > 0 ? batch_s / bench_s : 0;
            std::printf("Incremental total %.2f s vs batch %.2f s => incremental %.2fx %s\n",
                        bench_s, batch_s, speedup, speedup < 1 ? "faster" : "slower");
            // Also compare single final incremental rebuild vs batch: if interval 0, bench_s is
            // inserts + final rebuild; batch is full build. Show ratio.
            if (opts.rebuild_interval == 0) {
                double ratio = batch_s > 0 ? (final_rebuild_ms / 1000.0) / batch_s : 0;
                std::printf("Final rebuild only %.3f s vs batch %.3f s (%.2f%%)\n",
                            final_rebuild_ms / 1000.0, batch_s, ratio * 100.0);
            }
        }

        // Patch vs full microbench
        if (opts.patch_microbench) {
            std::printf("\n--- G1 patch_knn_graph vs knn_graph microbench (dirty=1, d=384) ---\n");
            std::printf("%-8s %-12s %-12s %-8s %-6s\n", "n", "knn_ms", "patch_ms", "speedup", "ok");
            std::vector<std::size_t> sizes = {100, 250, 500, 1000, 2000, 5000};
            for (std::size_t n : sizes) {
                if (n > 5000) continue;
                // generate random normalized embeddings deterministically
                std::vector<core::Embedding> cents(n);
                // use corpus embeddings for first n if available else synthetic
                for (std::size_t i = 0; i < n; ++i) {
                    std::string txt = (i < corpus.size())
                                          ? corpus[i]
                                          : ("synthetic sentence number " + std::to_string(i));
                    auto v = embedder.embed(txt);
                    cents[i] = core::Embedding{v};
                }
                // Build old graph for n-1 then add one
                std::vector<core::Embedding> old_cents, new_cents;
                if (n >= 1) {
                    old_cents.assign(cents.begin(),
                                     cents.begin() + static_cast<std::ptrdiff_t>(n - 1));
                    new_cents = cents;
                } else {
                    old_cents = cents;
                    new_cents = cents;
                }
                maintain::Graph old_g;
                if (!old_cents.empty()) {
                    old_g = maintain::knn_graph(old_cents, opts.k_neighbors);
                    // pad to n size for old_graph when comparing: old_graph has n-1 vertices, patch
                    // expects old_graph.size == n or n-? we pass old_graph with n vertices where
                    // last is empty? Actually patch expects old_graph.adj.size() == n, but handles
                    // mismatch via old_has_edge guard. To get realistic old_graph of size n, we
                    // need graph for n with one dirty: we aged. Simpler: compute full knn for n,
                    // then perturb one centroid to make dirty. For microbench we want dirty=1
                    // (last). So we need old_centroids = new_centroids except last differs
                    // slightly.
                }
                // Alternative microbench: take new_cents, create old_cents as new_cents copy but
                // last vector zeroed, old graph from old_cents, then patch to new. Simpler: measure
                // knn_graph(new) vs patch where old_graph is knn of new with one dirty (worst case
                // we recompute). To make patch meaningful, we construct old_centroids = new_cents,
                // but old_graph = knn(new) — that would be zero dirty case (no change) -> patch
                // would be artificially fast via carry. So we need genuine dirty.

                // Do: old_cents = new_cents with last embedding perturbed; old_g = knn(old_cents)
                // Then patch to new_cents dirty = {n-1}
                if (n >= 2) {
                    std::vector<core::Embedding> oc = new_cents;
                    // perturb last by adding small delta to first dim
                    if (!oc.back().values.empty()) oc.back().values[0] += 0.01f;
                    // re-normalize? Not needed, knn uses cosine with norm.
                    old_g = maintain::knn_graph(oc, opts.k_neighbors);
                    std::vector<core::Embedding> oc2 =
                        oc;  // need old_centroids vector for patch signature
                    // patch needs old_centroids (for eviction check) and new_centroids
                    auto t_full0 = Clock::now();
                    maintain::Graph full = maintain::knn_graph(new_cents, opts.k_neighbors);
                    auto t_full1 = Clock::now();
                    double full_ms = ms_between(t_full0, t_full1);
                    auto t_patch0 = Clock::now();
                    // Identity old->new mapping: the last vertex is the single dirty
                    // (its old centroid was perturbed above).
                    std::vector<std::size_t> old_pos(n);
                    for (std::size_t i = 0; i < n; ++i)
                        old_pos[i] = i;
                    maintain::Graph patched =
                        maintain::patch_knn_graph(old_g, oc2, new_cents, old_pos, opts.k_neighbors);
                    auto t_patch1 = Clock::now();
                    double patch_ms = ms_between(t_patch0, t_patch1);
                    bool ok = (patched.adj.size() == full.adj.size());
                    if (ok) {
                        for (std::size_t i = 0; i < full.adj.size() && ok; ++i) {
                            if (full.adj[i].size() != patched.adj[i].size())
                                ok = false;
                            else {
                                for (std::size_t j = 0; j < full.adj[i].size(); ++j) {
                                    if (full.adj[i][j].to != patched.adj[i][j].to) {
                                        ok = false;
                                        break;
                                    }
                                    // weight compare with epsilon 1e-6
                                    if (std::abs(full.adj[i][j].weight - patched.adj[i][j].weight) >
                                        1e-5)
                                        ok = false;
                                }
                            }
                        }
                    }
                    double speedup = patch_ms > 1e-9 ? full_ms / patch_ms : 0;
                    std::printf("%-8zu %-12.3f %-12.3f %-8.2f %-6s\n", n, full_ms, patch_ms,
                                speedup, ok ? "bit-id" : "MISMATCH");
                } else {
                    // n=1 trivial
                    auto t0 = Clock::now();
                    maintain::Graph full = maintain::knn_graph(new_cents, opts.k_neighbors);
                    auto t1 = Clock::now();
                    double full_ms = ms_between(t0, t1);
                    std::printf("%-8zu %-12.3f %-12s %-8s %-6s\n", n, full_ms, "-", "-", "n/a");
                }
            }
        }

        std::printf("\nDone. out_dir=%s\n", opts.out_dir.string().c_str());
        return EXIT_SUCCESS;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "setr-bench-insert: fatal: %s\n", ex.what());
        return EXIT_FAILURE;
    }
}
