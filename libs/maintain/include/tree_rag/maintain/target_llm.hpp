#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace tree_rag::maintain {

// One chat-completions turn, mapped 1:1 to the OpenAI wire format. `role` is the
// standard OpenAI tri-state: "system" | "user" | "assistant".
struct ChatMessage {
    std::string role;
    std::string content;
};

// The request shape of a single `complete()` call. Mirrors the OpenAI
// chat-completions request fields `messages`, `temperature`, `max_tokens`.
struct ChatParams {
    std::vector<ChatMessage> messages;
    float temperature;
    std::size_t max_tokens;
};

// The single success payload of `complete()`: the assistant text.
struct ChatResult {
    std::string content;
};

// Abstract Target LLM — the model that consumes tree cuts as context. It is the
// maintenance-only surface of ADR-0007 §8: TargetLLM is NEVER invoked on the query
// path (online invariant, ADR-0002 §6), which is enforced structurally by living in
// `tree_rag_maintain` (offline) rather than `tree_rag_core` (online).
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
    TargetLLM(const TargetLLM&) = delete;
    TargetLLM& operator=(const TargetLLM&) = delete;

    // Performs one chat-completions round-trip. Thread-safety contract: concurrent
    // calls from multiple threads are supported, and each implementation must
    // guarantee thread safety of `complete()` (no other methods are promised).
    // Success-or-throw contract: on success returns the assistant content; on
    // failure throws (never returns a partially-satisfied result) — retry policy
    // lives entirely inside the impl.
    virtual ChatResult complete(const ChatParams&) const = 0;
};

}  // namespace tree_rag::maintain
