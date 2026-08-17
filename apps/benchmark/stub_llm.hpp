#pragma once

#include <atomic>
#include <cstddef>

#include "setr/maintain/summarize_subtree.hpp"
#include "setr/maintain/target_llm.hpp"

namespace setr::bench {

// The deterministic TargetLLM stand-in for benchmark builds (slice E15). It is
// content-faithful BY CONSTRUCTION: the draft is derived from the incoming
// summarize prompt — the joined text portions of its "Child N: …" lines, capped
// to 4·B−12 characters where B is the OUTPUT budget: the sent children total M_sent
// parsed from the prompt's "Budget:" line, or `summary_token_cap` when that cap
// is engaged (cap > 0) and smaller than M_sent — the SAME engagement rule as
// SummarizeOptions.summary_token_cap, so the stub drafts to exactly the budget
// the summarizer asks for. estimate_tokens(p) = max(1, size/4) ≤ B holds for
// size ≤ 4B+3 (the summarize_subtree.cpp hard-truncate contract), so a 4B−12
// cap yields ≤ B−3 tokens: the draft always passes the budget check and the
// (E4) re-prompt never fires. Different child sets produce different joined
// texts, hence different drafts — no degenerate identical summaries.
//
// Fail fast: a prompt without "Child N: …" lines or without a parseable
// "Budget:" line throws std::logic_error — the prompt shape changed and
// guessing would silently corrupt every draft.
class StubLlm final : public maintain::TargetLLM {
  public:
    // Mirrors SummarizeOptions.summary_token_cap: ship default
    // kDefaultSummaryTokenCap; 0 = off (the draft cap derives from raw M).
    explicit StubLlm(std::size_t summary_token_cap = maintain::kDefaultSummaryTokenCap)
        : summary_token_cap_(summary_token_cap) {}

    maintain::ChatResult complete(const maintain::ChatParams &params) const override;

    // Total calls made (llm_calls record; the per-rung CSV probe is CountingLlm,
    // which wraps whichever impl — stub or real — is engaged). The counter is
    // atomic, so counts stay exact when build-path LLM concurrency lands.
    std::size_t call_count() const { return call_count_.load(); }

  private:
    std::size_t summary_token_cap_;
    mutable std::atomic<std::size_t> call_count_{0};
};

// Counts every complete() round-trip of an underlying TargetLLM (stub or real)
// — the benchmark's llm_calls probe, honest for both impls. The counter is
// atomic, so counts stay exact when build-path LLM concurrency lands.
class CountingLlm final : public maintain::TargetLLM {
  public:
    explicit CountingLlm(const maintain::TargetLLM &inner) : inner_(inner) {}

    maintain::ChatResult complete(const maintain::ChatParams &params) const override {
        ++call_count_;
        return inner_.complete(params);
    }

    // Delegate the context window to the wrapped impl (the benchmark's real-LLM
    // path gets the configured value; the stub's SIZE_MAX default passes through).
    std::size_t context_window() const override { return inner_.context_window(); }

    std::size_t call_count() const { return call_count_.load(); }

  private:
    const maintain::TargetLLM &inner_;
    mutable std::atomic<std::size_t> call_count_{0};
};

}  // namespace setr::bench
