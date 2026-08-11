// OnnxEmbedder smoke test (slice 3) — gated on the presence of the model file.
//
// The .onnx is not committed (see libs/embed README / fetch script), so this test
// SKIPs (exit code 77, wired via SKIP_RETURN_CODE) when the model is absent. When
// present, it loads the real model, runs a couple of embeddings, validates the
// output properties, measures single-call latency, and does a coarse semantic
// sanity check (near duplicates more similar than unrelated text). The golden
// tokenization itself is covered (unconditionally) by wordpiece_test.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "tree_rag/embed/onnx_embedder.hpp"

namespace embed = tree_rag::embed;

namespace {

double l2_norm(const std::vector<float>& v) {
    double acc = 0.0;
    for (const float x : v) acc += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(acc);
}

double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return dot;  // both are unit-norm
}

}  // namespace

int main() {
    const std::filesystem::path model = embed::default_all_minilm_model_path();
    const std::filesystem::path vocab = embed::default_all_minilm_vocab_path();

    if (!std::filesystem::exists(model)) {
        std::fprintf(stderr,
                     "SKIP: model '%s' not present; skipping OnnxEmbedder smoke "
                     "(fetch with scripts/fetch_all_minilm_l6_v2.sh)\n",
                     model.c_str());
        return 77;
    }

    try {
        embed::OnnxEmbedderConfig cfg;
        cfg.model_path = model;
        cfg.vocab_path = vocab;
        const embed::OnnxEmbedder em(cfg);

        std::fprintf(stderr, "dim()=%zu max_seq_length=%zu\n", em.dim(),
                     em.max_seq_length());
        if (em.dim() != 384) {
            std::fprintf(stderr, "FAIL: expected dim 384\n");
            return 1;
        }

        // Warm up once (session/thread pool + memory allocator).
        (void)em.embed("warmup");

        const std::vector<std::string> texts = {
            "The quick brown fox jumps over the lazy dog.",
            "A fast auburn fox leaps across the sleepy hound.",
            "Quantum chromodynamics describes the strong force."};
        std::vector<std::vector<float>> vecs(texts.size());

        const auto t0 = std::chrono::high_resolution_clock::now();
        for (std::size_t i = 0; i < vecs.size(); ++i) {
            vecs[i] = em.embed(texts[i]);
        }
        const auto t1 = std::chrono::high_resolution_clock::now();
        const double per_call_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() /
            static_cast<double>(texts.size());

        for (std::size_t i = 0; i < vecs.size(); ++i) {
            const double n = l2_norm(vecs[i]);
            std::fprintf(stderr, "[%zu] norm=%.6f dim=%zu -> %.4f %.4f %.4f ...\n", i, n,
                         vecs[i].size(), vecs[i][0], vecs[i][1], vecs[i][2]);
            if (std::fabs(n - 1.0) > 1e-4) {
                std::fprintf(stderr, "FAIL: embedding not unit-norm (norm=%f)\n", n);
                return 1;
            }
        }

        const double sim_dupe = cos_sim(vecs[0], vecs[1]);
        const double sim_unrelated = cos_sim(vecs[0], vecs[2]);
        std::fprintf(stderr, "cos(sentence1, near-duplicate)=%.4f\n", sim_dupe);
        std::fprintf(stderr, "cos(sentence1, unrelated)=%.4f\n", sim_unrelated);
        std::fprintf(stderr, "latency: %.3f ms per embed() call\n", per_call_ms);
        if (!(sim_dupe > sim_unrelated)) {
            std::fprintf(stderr, "FAIL: semantic ordering violated\n");
            return 1;
        }

        // Concurrent thread-safety check: kThreads threads x kIterations embeddings
        // of the fixed texts, every result bit-identical to the serial golden
        // vectors computed above (same session, same inputs, same op order).
        // embed() is const over an immutable tokenizer + shared session; each call
        // builds fresh input tensors/run options and Session::Run is thread-safe.
        // Bit-exact equality under concurrent Runs is the documented assumption; a
        // future ORT release that is nondeterministic in parallel trips this check.
        {
            constexpr std::size_t kThreads = 4;
            constexpr std::size_t kIterations = 10;

            // One mismatch counter per thread (distinct slots, no atomics needed).
            std::vector<int> thread_mismatches(kThreads, 0);
            std::vector<std::thread> threads;
            threads.reserve(kThreads);
            for (std::size_t t = 0; t < kThreads; ++t) {
                threads.emplace_back([&em, &texts, &vecs, &thread_mismatches, t] {
                    int local_mismatches = 0;
                    for (std::size_t it = 0; it < kIterations; ++it) {
                        for (std::size_t i = 0; i < texts.size(); ++i) {
                            const std::vector<float> got = em.embed(texts[i]);
                            if (got.size() != vecs[i].size() ||
                                !std::equal(got.begin(), got.end(), vecs[i].begin())) {
                                ++local_mismatches;
                                std::fprintf(stderr,
                                             "  FAIL: thread %zu iter %zu text %zu differs "
                                             "from serial golden\n",
                                             t, it, i);
                            }
                        }
                    }
                    thread_mismatches[t] = local_mismatches;  // own slot, no data race
                });
            }
            for (std::thread& th : threads) {
                th.join();
            }

            int total_mismatches = 0;
            for (const int m : thread_mismatches) {
                total_mismatches += m;
            }
            if (total_mismatches != 0) {
                std::fprintf(stderr,
                             "FAIL: %d concurrent embeddings differed from serial golden\n",
                             total_mismatches);
                return 1;
            }
            std::fprintf(stderr,
                         "concurrent: %zu threads x %zu embeddings, all bit-identical to "
                         "serial golden\n",
                         kThreads, kIterations);
        }

        std::fprintf(stderr, "onnx smoke test: all passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
