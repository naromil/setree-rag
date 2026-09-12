// OnnxEmbedder concurrency regression test — gated on the presence of the model
// file, mirroring onnx_smoke.cpp (SKIP_RETURN_CODE 77 when the asset is absent).
//
// The embedding path runs CONCURRENTLY in production: the engine's interaction
// thread embeds prompts for retrieve while the maintenance pass — driven by the
// orchestrator's Bun Worker through the same engine handle, on the pass thread —
// embeds assertions and summaries. Both share ONE OnnxEmbedder instance (the
// engine handle owns it; the pass is one `maintenance_run` call carrying that
// embedder). This test embeds a fixed set of strings once single-threaded (the
// reference), then runs 8 threads x 10 iterations over the SAME embedder object
// and asserts every concurrent result matches the reference within a small
// absolute tolerance per component.
//
// Tolerance (1e-4 absolute), not bit-exact equality: embed() is deterministic in
// serial use (fixed inputs, fixed op order — see onnx_embedder.cpp), but ORT's
// intra-op thread pool may legally reorder float reductions when Runs overlap, so
// bit equality across concurrent Runs is not guaranteed by the runtime (the
// onnx_smoke test additionally asserts bit-exactness at 4 threads as a stronger
// check). Unit-norm vectors have all components in [-1, 1], so 1e-4 absolute is
// ~1e-4 relative — orders of magnitude tighter than any data-race symptom
// (corrupted shared buffers / garbage values) and loose enough to absorb
// legitimate kernel nondeterminism.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "setr/embed/onnx_embedder.hpp"

namespace embed = setr::embed;

namespace {

// True when a and b have the same size and differ by at most `tol` in every
// component (compared in double to avoid float rounding on the tolerance).
bool near(const std::vector<float> &a, const std::vector<float> &b, float tol) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) >
            static_cast<double>(tol)) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    const std::filesystem::path model = embed::default_all_minilm_model_path();
    const std::filesystem::path vocab = embed::default_all_minilm_vocab_path();

    if (!std::filesystem::exists(model)) {
        std::fprintf(stderr,
                     "SKIP: model '%s' not present; skipping OnnxEmbedder concurrency "
                     "test (fetch with scripts/fetch_all_minilm_l6_v2.sh)\n",
                     model.c_str());
        return 77;
    }

    try {
        embed::OnnxEmbedderConfig cfg;
        cfg.model_path = model;
        cfg.vocab_path = vocab;
        const embed::OnnxEmbedder em(cfg);

        const std::vector<std::string> texts = {
            "The quick brown fox jumps over the lazy dog.",
            "A fast auburn fox leaps across the sleepy hound.",
            "Quantum chromodynamics describes the strong force.",
            "Concurrent embeddings must agree with the serial reference even when "
            "many threads share one session, run after run after run."};
        std::vector<std::vector<float>> reference(texts.size());

        // Warm up once (session/thread pool + memory allocator), then compute the
        // single-threaded reference the concurrent phase is compared against.
        (void)em.embed("warmup");
        for (std::size_t i = 0; i < texts.size(); ++i) {
            reference[i] = em.embed(texts[i]);
            if (reference[i].size() != em.dim()) {
                std::fprintf(stderr, "FAIL: reference embedding %zu has dim %zu, expected %zu\n", i,
                             reference[i].size(), em.dim());
                return 1;
            }
        }

        constexpr std::size_t kThreads = 8;
        constexpr std::size_t kIterations = 10;
        constexpr float kTolerance = 1e-4F;

        // One mismatch counter per thread (distinct slots, no atomics needed).
        std::vector<int> thread_mismatches(kThreads, 0);
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (std::size_t t = 0; t < kThreads; ++t) {
            threads.emplace_back([&em, &texts, &reference, &thread_mismatches, t] {
                int local_mismatches = 0;
                for (std::size_t it = 0; it < kIterations; ++it) {
                    for (std::size_t i = 0; i < texts.size(); ++i) {
                        const std::vector<float> got = em.embed(texts[i]);
                        if (!near(got, reference[i], kTolerance)) {
                            ++local_mismatches;
                            std::fprintf(stderr,
                                         "  FAIL: thread %zu iter %zu text %zu differs from "
                                         "serial reference\n",
                                         t, it, i);
                        }
                    }
                }
                thread_mismatches[t] = local_mismatches;  // own slot, no data race
            });
        }
        for (std::thread &th : threads) {
            th.join();
        }

        int total_mismatches = 0;
        for (const int m : thread_mismatches) {
            total_mismatches += m;
        }
        if (total_mismatches != 0) {
            std::fprintf(stderr, "FAIL: %d concurrent embeddings differed from serial reference\n",
                         total_mismatches);
            return 1;
        }
        std::fprintf(stderr,
                     "concurrent: %zu threads x %zu iterations x %zu texts, all within %g "
                     "absolute per component of the serial reference\n",
                     kThreads, kIterations, texts.size(), static_cast<double>(kTolerance));
        std::fprintf(stderr, "onnx concurrency test: all passed\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
