#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/embed/wordpiece_tokenizer.hpp"

// The OnnxRuntime C++ API is only needed in the .cpp; the header stays lean by
// holding the session behind a pimpl.
namespace Ort {
class Session;
class Env;
}  // namespace Ort

namespace setr::embed {

// Constructor configuration for OnnxEmbedder. Both paths are required to be
// present; leave them empty to resolve from the environment / vendored asset dir
// via default_all_minilm_*_path().
struct OnnxEmbedderConfig {
    std::filesystem::path model_path;
    std::filesystem::path vocab_path;
    std::size_t max_seq_length = 256;  // all-MiniLM-L6-v2 sentence-transformers default
};

// Default resolved path to the vendored all-MiniLM-L6-v2 vocab.txt (env override
// SETR_ALL_MINILM_VOCAB_PATH, else the committed asset dir).
std::filesystem::path default_all_minilm_vocab_path();

// Default resolved path to the all-MiniLM-L6-v2 model.onnx (env override
// SETR_ALL_MINILM_MODEL_PATH, else the asset dir where the fetch script
// deposits it). Does NOT require the file to exist.
std::filesystem::path default_all_minilm_model_path();

// The first concrete Embedder implementation: all-MiniLM-L6-v2 via ONNX Runtime
// (CPU EP). Runs the WordPiece tokenizer, then the model forward pass, then
// mean-pools over the non-pad tokens and L2-normalizes — exactly the
// sentence-transformers pooling pipeline this model was trained with.
//
// THREAD SAFETY: embed() is safe to call concurrently from multiple threads.
// Each call builds FRESH input tensors and RunOptions over the shared session
// (ONNX Runtime documents Session::Run as thread-safe), and the tokenizer is
// immutable after construction. The session is configured with
// intra_op_num_threads = hardware_concurrency — many cores parallelize the ONNX
// ops INSIDE one call; concurrency across calls is safe regardless of that knob.
class OnnxEmbedder final : public setr::core::Embedder {
  public:
    // Throws std::runtime_error if the model or vocab file is absent/unreadable.
    explicit OnnxEmbedder(const OnnxEmbedderConfig &config);

    // Convenience: explicit model + vocab paths, default max_seq_length.
    OnnxEmbedder(const std::filesystem::path &model_path, const std::filesystem::path &vocab_path);

    ~OnnxEmbedder() override;

    // Returns the 384-dim, L2-normalized sentence embedding.
    std::vector<float> embed(std::string_view text) const override;

    // Pays the embedder's one-time lazy costs NOW instead of inside the first
    // query: one inference over a fixed sentinel string materializes whatever
    // ONNX Runtime defers past Session construction (the intra-op thread pool,
    // the CPU arena, first-touch of the weight pages). embed() is <10 ms warm on
    // CPU, so the constant is negligible; leaving it unpaid would put it inside
    // the query path's latency budget (ADR-0005 §5) for whoever embeds first.
    // Throws whatever embed() throws — a warm-up failure is a boot failure.
    // Safe to call more than once; the cost is paid again, the state is not.
    void warm_up() const;

    // 384 (all-MiniLM-L6-v2 hidden_size).
    std::size_t dim() const override { return 384; }

    std::size_t max_seq_length() const { return max_seq_length_; }

  private:
    WordPieceTokenizer tokenizer_;
    std::size_t max_seq_length_;
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
};

}  // namespace setr::embed
