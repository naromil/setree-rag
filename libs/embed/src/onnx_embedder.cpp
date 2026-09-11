// OnnxEmbedder: all-MiniLM-L6-v2 via ONNX Runtime (CPU EP).
//
// POOLING SCHEME (matches the model's sentence-transformers config — see
// 1_Pooling/config.json: pooling_mode_mean_tokens=true, cls=false, max=false):
//   1. Tokenize to [CLS] ... [SEP] ids (WordPieceTokenizer).
//   2. Run the model -> last_hidden_state [1, N, 384].
//   3. Mean-pool the token embeddings weighted by the attention mask (only the
//      real, non-pad positions contribute; padding is ignored).
//   4. L2-normalize the pooled vector.
// The exported ONNX graph has a single output `last_hidden_state` (confirmed by
// inspection), so the pooling + normalization are done here in C++.

#include "setr/embed/onnx_embedder.hpp"

#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <onnxruntime_cxx_api.h>
// Declares OrtSessionOptionsAppendExecutionProvider_CPU, which the C++ inline
// SessionOptions::AppendExecutionProvider_CPU must resolve.
#include <cpu_provider_factory.h>

#include "embed_config.h"

namespace setr::embed {

namespace {

// Active environment variable, else empty.
std::string env_or_empty(const char *name) {
    const char *v = std::getenv(name);
    return v == nullptr ? std::string{} : std::string{v};
}

// The all-MiniLM-L6-v2 asset directory: SETR_ALL_MINILM_ASSET_DIR when set and
// non-empty (the fetch script's own override), else the compiled-in directory.
std::filesystem::path asset_dir() {
    const std::string env = env_or_empty("SETR_ALL_MINILM_ASSET_DIR");
    if (!env.empty()) {
        return std::filesystem::path{env};
    }
    return std::filesystem::path{std::string(config::kAllMiniLmAssetDir)};
}

const char *kInputIds = "input_ids";
const char *kInputMask = "attention_mask";
const char *kInputTypes = "token_type_ids";
const char *kOutput = "last_hidden_state";

}  // namespace

// Asset resolution precedence (both resolvers below):
//   1. the explicit per-file env var (SETR_ALL_MINILM_VOCAB_PATH /
//      SETR_ALL_MINILM_MODEL_PATH) — a given path always wins,
//   2. SETR_ALL_MINILM_ASSET_DIR — the directory override shared with
//      scripts/fetch_all_minilm_l6_v2.sh,
//   3. the compiled-in asset directory (embed_config.h, itself configurable at
//      configure time with -DSETR_ALL_MINILM_ASSET_DIR=...).
std::filesystem::path default_all_minilm_vocab_path() {
    const std::string env = env_or_empty("SETR_ALL_MINILM_VOCAB_PATH");
    if (!env.empty()) return std::filesystem::path{env};
    return asset_dir() / "vocab.txt";
}

std::filesystem::path default_all_minilm_model_path() {
    const std::string env = env_or_empty("SETR_ALL_MINILM_MODEL_PATH");
    if (!env.empty()) return std::filesystem::path{env};
    return asset_dir() / "model.onnx";
}

OnnxEmbedder::OnnxEmbedder(const OnnxEmbedderConfig &config)
    : tokenizer_(config.vocab_path), max_seq_length_(config.max_seq_length),
      env_(std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "setr_embed")) {
    if (!std::filesystem::exists(config.model_path)) {
        throw std::runtime_error(
            "OnnxEmbedder: model file not found: " + config.model_path.string() +
            ". Run scripts/fetch_all_minilm_l6_v2.sh (or set "
            "SETR_ALL_MINILM_MODEL_PATH) to obtain it.");
    }

    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(static_cast<int>(std::thread::hardware_concurrency()));
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // CPU EP only — the system ORT build is CPU-only (no CUDA provider).
    options.AppendExecutionProvider_CPU(/*use_arena=*/1);

    session_ = std::make_unique<Ort::Session>(*env_, config.model_path.c_str(), options);
    const auto input_count = session_->GetInputCount();
    if (input_count != 3) {
        throw std::runtime_error("OnnxEmbedder: unexpected input count for the model.");
    }
}

OnnxEmbedder::OnnxEmbedder(const std::filesystem::path &model_path,
                           const std::filesystem::path &vocab_path)
    : OnnxEmbedder(OnnxEmbedderConfig{model_path, vocab_path, /*max_seq_length=*/256}) {
}

OnnxEmbedder::~OnnxEmbedder() = default;

void OnnxEmbedder::warm_up() const {
    // A fixed, non-empty sentinel: the tokens themselves are irrelevant (nothing
    // observes the vector) — the point is to make ONNX Runtime pay its deferred
    // first-Run work before any latency-budgeted query does.
    static constexpr std::string_view kSentinel = "setr embedder warm-up";
    (void)embed(kSentinel);
}

std::vector<float> OnnxEmbedder::embed(std::string_view text) const {
    const std::vector<std::int32_t> ids = tokenizer_.encode(text, max_seq_length_);
    const std::int64_t seq_len = static_cast<std::int64_t>(ids.size());
    const std::int64_t hidden = static_cast<std::int64_t>(dim());

    std::vector<std::int64_t> input_ids(static_cast<std::size_t>(seq_len));
    std::vector<std::int64_t> attention_mask(static_cast<std::size_t>(seq_len), 1);
    std::vector<std::int64_t> token_type_ids(static_cast<std::size_t>(seq_len), 0);
    // The sequence has no padding (we stop at [SEP]); every position is attended.
    for (std::size_t i = 0; i < static_cast<std::size_t>(seq_len); ++i) {
        input_ids[i] = ids[i];
    }

    const std::array<std::int64_t, 2> shape{1, seq_len};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_ids_t = Ort::Value::CreateTensor<std::int64_t>(
        mem_info, input_ids.data(), input_ids.size(), shape.data(), shape.size());
    Ort::Value mask_t = Ort::Value::CreateTensor<std::int64_t>(
        mem_info, attention_mask.data(), attention_mask.size(), shape.data(), shape.size());
    Ort::Value types_t = Ort::Value::CreateTensor<std::int64_t>(
        mem_info, token_type_ids.data(), token_type_ids.size(), shape.data(), shape.size());

    std::array<const char *, 3> input_names{kInputIds, kInputMask, kInputTypes};
    std::array<Ort::Value, 3> inputs{std::move(input_ids_t), std::move(mask_t), std::move(types_t)};
    const std::array<const char *, 1> output_names{kOutput};

    Ort::RunOptions run_options;
    const auto outputs = session_->Run(run_options, input_names.data(), inputs.data(),
                                       inputs.size(), output_names.data(), output_names.size());
    if (outputs.size() != 1) {
        throw std::runtime_error("OnnxEmbedder: model returned an unexpected number of outputs.");
    }
    const auto &out = outputs[0];
    const std::vector<std::int64_t> out_shape = out.GetTensorTypeAndShapeInfo().GetShape();
    if (out_shape.size() != 3 || out_shape[1] != seq_len || out_shape[2] != hidden) {
        throw std::runtime_error("OnnxEmbedder: unexpected model output shape.");
    }
    const float *data = out.GetTensorData<float>();

    // Mean-pool over attended (non-pad) tokens. Every position here is attended,
    // so the mean is over all seq_len tokens.
    std::vector<float> pooled(static_cast<std::size_t>(hidden), 0.0F);
    for (std::int64_t t = 0; t < out_shape[1]; ++t) {
        const float *row = data + t * hidden;
        for (std::int64_t d = 0; d < hidden; ++d) {
            pooled[static_cast<std::size_t>(d)] += row[d];
        }
    }
    const float inv = 1.0F / static_cast<float>(seq_len);
    for (float &v : pooled) {
        v *= inv;
    }

    // L2-normalize to unit length (sentence-transformers F.normalize(p=2)).
    float norm = 0.0F;
    for (const float v : pooled) {
        norm += v * v;
    }
    norm = std::sqrt(norm);
    if (norm > 0.0F) {
        for (float &v : pooled) {
            v /= norm;
        }
    }
    return pooled;
}

}  // namespace setr::embed
