// Shared zero-dependency assert harness for the maintain tests. Each test is a
// standalone binary with its own main(), so this is header-only: the CHECK
// macro, float/tree helpers, and the common test doubles (FakeEmbedder,
// NoopTreeStore, TempDb). Specialized fakes that differ per suite — the
// scripted FakeLLM variants, ContentFakeLLM, MarkerThrowLLM, the request
// loggers — intentionally stay in their own files.
#pragma once

#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_store.hpp"

// The shared failure counter: one per test binary (the harness is included by
// exactly one TU per binary).
inline int g_failures = 0;

#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

// Floating-point equality within an explicit tolerance (binary-exact dyadic
// coordinates used in the hand-computed expectations stay well inside this).
[[maybe_unused]] inline constexpr double kTol = 1e-4;

// The "!!!THROW!!!" sentinel convention of the scripted FakeLLM fakes.
[[maybe_unused]] inline constexpr const char *kThrowSentinel = "!!!THROW!!!";

inline setr::core::Embedding make_emb(std::vector<float> values) {
    setr::core::Embedding e;
    e.values = std::move(values);
    return e;
}

// A dimension-stable embedder for the maintenance path: explicit `overrides` for
// the assertion texts whose coordinates a test controls, otherwise a
// deterministic FNV-1a-hash-seeded vector in [-1, 1) so nothing degenerates to
// all-zeros. `embed_count()` exposes how many texts the pipeline embedded.
// Not safe to mutate concurrently: embed() reads the override map without a
// lock (an override MAY return a wrong-size vector; that is the embedder-
// contract corruption the fail-fast tests rely on).
class FakeEmbedder : public setr::core::Embedder {
  public:
    explicit FakeEmbedder(std::size_t dim) : dim_(dim) {}

    std::size_t dim() const override { return dim_; }

    std::vector<float> embed(std::string_view text) const override {
        ++embed_count_;
        const std::string key(text);
        const auto it = overrides.find(key);
        if (it != overrides.end()) {
            return it->second;
        }
        std::uint64_t h = 1469598103934665603ULL;
        for (const char c : key) {
            h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
            h *= 1099511628211ULL;
        }
        std::vector<float> v(dim_, 0.0F);
        for (std::size_t i = 0; i < dim_; ++i) {
            h = h * 6364136223846793005ULL + 1442695040888963407ULL;
            const std::uint64_t lane = (h >> 33) % 2000;
            v[i] = static_cast<float>(static_cast<int>(lane) - 1000) / 1000.0F;
        }
        return v;
    }

    std::size_t embed_count() const { return embed_count_.load(); }

    // text -> exact embedding.
    std::map<std::string, std::vector<float>> overrides;

  private:
    std::size_t dim_;
    mutable std::atomic<std::size_t> embed_count_{0};
};

// A TreeStore that absorbs saves without persisting — the abstract-interface
// test double for every case where persistence is not the thing under test.
class NoopTreeStore : public setr::core::TreeStore {
  public:
    void save_tree(const setr::core::Tree &) override {}
    setr::core::Tree load_tree() const override {
        throw std::runtime_error("NoopTreeStore: load_tree unsupported in this test");
    }
};

// A unique temp DB path under the system temp dir; removed on destruction.
// The default prefix is shared — the pid + per-process serial keep names
// unique even when test binaries run concurrently.
struct TempDb {
    std::filesystem::path path;
    explicit TempDb(const char *prefix = "setr_maintain_test") {
        const std::string name = std::string(prefix) + "_" +
                                 std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                                 std::to_string(serial());
        path = std::filesystem::temp_directory_path() / name;
    }
    ~TempDb() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

  private:
    static int serial() {
        static int s = 0;
        return s++;
    }
};

// Floating-point equality within kTol; an empty vector counts as all-zero
// (PERF 5: leaf fidelity is now empty rather than a d_emb zero vector).
inline bool floats_approx(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        auto is_all_zero = [](const std::vector<float> &v) {
            for (float x : v) {
                if (std::fabs(static_cast<double>(x)) > kTol) {
                    return false;
                }
            }
            return true;
        };
        if (a.empty() && is_all_zero(b)) {
            return true;
        }
        if (b.empty() && is_all_zero(a)) {
            return true;
        }
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) > kTol) {
            return false;
        }
    }
    return true;
}

inline bool emb_approx(const setr::core::Embedding &a, const setr::core::Embedding &b) {
    return floats_approx(a.values, b.values);
}

// Number of nodes in the flat arena (Tree::size(), the dense count 0..N-1).
inline std::size_t node_count(const setr::core::Tree &t) {
    return t.size();
}

// The set of nodes reachable from the root by child_id traversal.
inline std::vector<bool> reachable_from_root(const setr::core::Tree &t) {
    const std::size_t n = node_count(t);
    std::vector<bool> seen(n, false);
    std::vector<setr::core::NodeId> stack{t.root()};
    while (!stack.empty()) {
        const setr::core::NodeId id = stack.back();
        stack.pop_back();
        const std::size_t idx = static_cast<std::size_t>(id);
        if (idx >= n || seen[idx]) {
            continue;
        }
        seen[idx] = true;
        for (const setr::core::NodeId child : t.node(id).child_ids) {
            stack.push_back(child);
        }
    }
    return seen;
}

// True when two float vectors are BIT-identical (raw bit patterns via
// bit_cast): the parity contract demands byte-identical content, so any
// -0.0/0.0 difference or reordering must FAIL loudly, not pass approximately.
inline bool bit_exact_floats(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
            return false;
        }
    }
    return true;
}

// Fail-fast assertions: a call that throws the expected exception type returns
// true; any OTHER exception type propagates (a wrong-type throw is a loud test
// failure).
inline bool throws_logic_error(const std::function<void()> &fn) {
    try {
        fn();
    } catch (const std::logic_error &) {
        return true;
    }
    return false;
}

inline bool throws_invalid_argument(const std::function<void()> &fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}
