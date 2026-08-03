#pragma once

#include <string>

#include <curl/curl.h>

#include "tree_rag/maintain/target_llm.hpp"

namespace tree_rag::maintain {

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
// with a JSON {"model", "messages", "temperature", "max_tokens"} body, headers
// Content-Type: application/json and (iff api_key is set) Authorization: Bearer <key>.
//
// Lifecycle: construct ONCE per maintenance pass and reuse the instance across all
// subtree operations in that pass — the underlying libcurl easy handle (and thus the
// HTTP connection) is kept alive for the object's lifetime, so repeated `complete()`
// calls reuse the connection rather than reconnecting each time.
//
// Retry policy (E2), bounded to transient failures only:
//   * retries ONLY on CURLE_COULDNT_CONNECT, CURLE_OPERATION_TIMEDOUT, HTTP 5xx
//   * HTTP 4xx and malformed response JSON are permanent: throw immediately
//   * max `max_retries` attempts total, backoff 250ms / 500ms / 1000ms between retries
//   * after retries are exhausted: throw std::runtime_error with the last error
// Callers see a single success-or-throw contract; no retry logic anywhere else.
//
// Errors: constructor throws std::invalid_argument on an empty base_url; `complete()`
// throws std::runtime_error on transport/HTTP/parse failures.
class OpenAiCompatibleLlm final : public TargetLLM {
   public:
    explicit OpenAiCompatibleLlm(OpenAiCompatibleLlmConfig config);
    ~OpenAiCompatibleLlm() override;

    OpenAiCompatibleLlm(const OpenAiCompatibleLlm&) = delete;
    OpenAiCompatibleLlm& operator=(const OpenAiCompatibleLlm&) = delete;

    ChatResult complete(const ChatParams& params) const override;

   private:
    mutable std::string response_body_;  // scratch buffer fed by curl's write callback
    OpenAiCompatibleLlmConfig config_;
    CURL* handle_;
};

}  // namespace tree_rag::maintain
