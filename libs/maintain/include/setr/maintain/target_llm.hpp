#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace setr::maintain {

// One chat-completions turn, mapped 1:1 to the OpenAI wire format. `role` is the
// standard OpenAI tri-state: "system" | "user" | "assistant".
struct ChatMessage {
    std::string role;
    std::string content;
};

// The request shape of a single `complete()` call. Mirrors the OpenAI
// chat-completions request fields `messages` and `temperature`; it carries NO
// `max_tokens` — the client NEVER sends a hard length cap to the endpoint
// (ADR-0011 amendment). Length constraints are a SOFT ask in the prompt plus
// the ALGORITHM's own truncation; thinking (reasoning_content) is unbounded
// and never counted.
struct ChatParams {
    std::vector<ChatMessage> messages;
    float temperature = 0.0F;
};

// The single success payload of `complete()`: the assistant text, plus the
// reasoning model's `reasoning_content` when the model emits one.
struct ChatResult {
    std::string content;
    // `message.reasoning_content` from reasoning models (deepseek-v4-flash, ollama
    // qwen3); empty when the response carries none. Captured for wire fidelity and
    // diagnostics only — it is never used as summary text: content is the sole
    // summary source (see ADR-0012).
    std::string reasoning{};
};

// Abstract Target LLM — the model that consumes tree cuts as context. It is the
// maintenance-only surface of ADR-0007 §8: TargetLLM is NEVER invoked on the query
// path (online invariant, ADR-0002 §6), which is enforced structurally by living in
// `setr_maintain` (offline) rather than `setr_core` (online).
//
// M1 design: ONE generic `complete()` method. The role of a call — summarization
// vs re-clustering — is expressed by the prompt TEMPLATE supplied by the caller,
// not by typed methods per role. No streaming in v0: each call is a request/response
// round-trip returning the full assistant text.
//
// Implementations are constructed once per maintenance pass and reused across all
// subtree operations in that pass (connection/socket reuse). Implementations are
// safe for concurrent use: a single instance may be shared by multiple threads.
class TargetLLM {
  public:
    virtual ~TargetLLM() = default;
    TargetLLM() = default;
    TargetLLM(const TargetLLM &) = delete;
    TargetLLM &operator=(const TargetLLM &) = delete;

    // Performs one chat-completions round-trip. Thread-safety contract: concurrent
    // calls from multiple threads are supported, and each implementation must
    // guarantee thread safety of `complete()` (no other methods are promised).
    // Success-or-throw contract: on success returns the assistant content; on
    // failure throws (never returns a partially-satisfied result) — retry policy
    // lives entirely inside the impl.
    virtual ChatResult complete(const ChatParams &) const = 0;

    // The LLM's input context-window size in tokens; SIZE_MAX = unknown/unbounded
    // (no truncation). Implementations that know their model's window override
    // this. The summarizer uses it to hard-truncate the children TEXTS (the
    // inputs) to fit when their total exceeds the window (ADR-0017 §8); a
    // SIZE_MAX (or absent) window means the inputs are never truncated.
    virtual std::size_t context_window() const { return std::numeric_limits<std::size_t>::max(); }
};

}  // namespace setr::maintain
