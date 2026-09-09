#pragma once

#include <cstddef>
#include <limits>
#include <string>

#include "setr/maintain/target_llm.hpp"

namespace setr::maintain {

// Configuration for the local OpenAI-compatible REST client. Local model servers
// (llama-server / Ollama / vLLM on the same GPU-capable host) expose the
// chat-completions wire format over HTTP, so one client speaks to both local and
// cloud endpoints — only `base_url` and `api_key` differ.
struct OpenAiCompatibleLlmConfig {
    std::string base_url;  // REQUIRED, no default. Local: "http://localhost:8080/v1".
                           // Cloud: "https://api.openai.com/v1"
    std::string api_key;   // Empty for local/Ollama. Only when non-empty is it sent as
                           // "Authorization: Bearer <key>".
    std::string model;     // e.g. "qwen2.5-7b" / "gpt-4o-mini". Empty => endpoint
                           // default (the "model" field is omitted from the request).
    int max_retries{3};    // Bounded retry: max total attempts (including the first),
                           // backoff 250ms / 500ms / 1000ms between retries. Values
                           // < 1 are treated as 1 (a single attempt, never retried).
    // The model's input context-window size in tokens (ADR-0017 §8): the
    // summarizer hard-truncates the children TEXTS to fit when their total
    // exceeds it. SIZE_MAX (the default) = unknown/unbounded — no truncation.
    std::size_t context_window{std::numeric_limits<std::size_t>::max()};
};

// The default whole-request transport bound, in seconds (CURLOPT_TIMEOUT_MS =
// timeout_s * 1000): 600s. A WALL-CLOCK TIME bound — never a size bound: the
// wire never carries max_tokens, and the algorithm (E4, ADR-0012) is the sole
// size truncator. The engine's llm_timeout_s override default and the
// constructor default share this constant (one default, no drift).
constexpr long kDefaultLlmTimeoutS = 600;

// Concrete local OpenAI-compatible REST client for the TargetLLM interface.
//
// Speaks the OpenAI chat-completions wire format: POST {base_url}/chat/completions
// with a JSON {"model", "messages", "temperature"} body — the client NEVER sends
// max_tokens (length constraints are a soft prompt ask, never a wire cap;
// ADR-0011 amendment) — and headers Content-Type: application/json and (iff
// api_key is set) Authorization: Bearer <key>.
//
// Lifecycle: construct ONCE per maintenance pass and reuse the instance across all
// subtree operations in that pass. Connection reuse is per-thread: each thread that
// calls `complete()` lazily creates its own libcurl easy handle on first use,
// reuses it across calls on that thread, and frees it at thread exit. `complete()`
// is safe to call concurrently from multiple threads; every call re-binds all
// per-call options (URL, Authorization header, request body, write target), so no
// state leaks between instances or threads.
//
// Retry policy (E2), bounded to transient failures only:
//   * retries ONLY on CURLE_COULDNT_CONNECT, CURLE_OPERATION_TIMEDOUT, HTTP 5xx
//   * HTTP 4xx and malformed response JSON are permanent: throw immediately
//   * max `max_retries` attempts total, backoff 250ms / 500ms / 1000ms between retries
//   * after retries are exhausted: throw std::runtime_error with the last error
// Callers see a single success-or-throw contract; no retry logic anywhere else.
//
// The whole-request transport timeout (timeout_s, CURLOPT_TIMEOUT_MS = timeout_s *
// 1000, default kDefaultLlmTimeoutS = 600) is a WALL-CLOCK bound on one request:
// it bounds TIME, never SIZE — a slow response is a retried/eventually-throwing
// transport failure, while output length is governed only by the algorithm's E4
// chain (soft ask -> one corrective re-prompt -> hard-truncate floor; ADR-0012).
//
// Errors: constructor throws std::invalid_argument on an empty base_url or a
// timeout_s < 1 (CURLOPT_TIMEOUT_MS 0 would silently mean "never time out"), or
// std::runtime_error if libcurl cannot create the constructing thread's easy
// handle; `complete()` throws std::runtime_error on transport/HTTP/parse failures.
class OpenAiCompatibleLlm final : public TargetLLM {
  public:
    // timeout_s: whole-request wall-clock transport bound in seconds; must be
    // >= 1 (0 or negative throws std::invalid_argument).
    explicit OpenAiCompatibleLlm(OpenAiCompatibleLlmConfig config,
                                 long timeout_s = kDefaultLlmTimeoutS);
    ~OpenAiCompatibleLlm() override;

    OpenAiCompatibleLlm(const OpenAiCompatibleLlm &) = delete;
    OpenAiCompatibleLlm &operator=(const OpenAiCompatibleLlm &) = delete;

    ChatResult complete(const ChatParams &params) const override;

    // The configured context-window size (SIZE_MAX default = no truncation).
    std::size_t context_window() const override { return config_.context_window; }

  private:
    OpenAiCompatibleLlmConfig config_;  // read-only after construction
    long timeout_s_;                    // wall-clock bound, read-only after construction
};

}  // namespace setr::maintain
