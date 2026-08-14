#pragma once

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
    long timeout_s{60};    // Whole-request timeout; long summaries are expected.
    int max_retries{3};    // Bounded retry: max total attempts (including the first),
                           // backoff 250ms / 500ms / 1000ms between retries. Values
                           // < 1 are treated as 1 (a single attempt, never retried).
};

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
// Errors: constructor throws std::invalid_argument on an empty base_url, or
// std::runtime_error if libcurl cannot create the constructing thread's easy
// handle; `complete()` throws std::runtime_error on transport/HTTP/parse failures.
class OpenAiCompatibleLlm final : public TargetLLM {
  public:
    explicit OpenAiCompatibleLlm(OpenAiCompatibleLlmConfig config);
    ~OpenAiCompatibleLlm() override;

    OpenAiCompatibleLlm(const OpenAiCompatibleLlm &) = delete;
    OpenAiCompatibleLlm &operator=(const OpenAiCompatibleLlm &) = delete;

    ChatResult complete(const ChatParams &params) const override;

  private:
    OpenAiCompatibleLlmConfig config_;  // read-only after construction
};

}  // namespace setr::maintain
