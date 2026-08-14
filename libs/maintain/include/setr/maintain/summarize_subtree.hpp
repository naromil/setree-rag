#pragma once

#include <cstddef>

#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/target_llm.hpp"

namespace setr::maintain {

// The ship-default soft output budget (future-work item 12): the summarizer is
// ASKED to output at most this many tokens whenever a node's children exceed it.
// ONE constant shared by SummarizeOptions and the benchmark's StubLlm, so the
// maintenance path and the benchmark stub engage the same budget (mirrors the
// kDefaultArityCap pattern in arity.hpp).
inline constexpr std::size_t kDefaultSummaryTokenCap = 100;

// Calibration knobs of the offset-aware summarizer (ADR-0005 §3, ADR-0006 §2).
// `epsilon` is the per-child fidelity floor (ε = α₁ · fidelity_baseline in the
// calibrated form; the caller supplies the concrete baseline-scaled value); a child
// whose ||fidelity|| is below it contributes no anchors. `k_anchor` is the anchor
// count per qualifying child (=3 v0 default). `alpha` is the own-fidelity gate for
// internal anchor candidates (=0.5 v0 default): an internal descendant X is an
// eligible anchor only while ||fidelity(X)|| < alpha · ||fidelity(C)|| (strict);
// leaves always pass.
struct SummarizeOptions {
    float epsilon{0.0F};      // α₁ · fidelity_baseline; ||fidelity(C)|| ≥ ε ⇒ C contributes anchors
    std::size_t k_anchor{3};  // top-k anchors per qualifying child
    float alpha{0.5F};        // own-fidelity gate for internal anchor candidates
    // Soft OUTPUT budget (future-work item 12): when engaged (> 0) and smaller
    // than the children's raw total M = Σ estimate_tokens(child.text), the
    // summarizer is ASKED to output at most `summary_token_cap` tokens — the
    // optimistic ask B = min(M, cap) filling system rule 5's "≤ X tokens"
    // length limit and the budget line's requirement clause. SOFT ask only:
    // the (E4) draft-vs-budget comparison, the correction line, and the
    // hard-truncate floor (char limit 4·M + 3) key to the raw M, never the
    // cap — never a hard limit: inputs are NEVER truncated, and the budget
    // line's "children total ≈ M" context clause keeps the raw M (only the
    // requirement clause states the ask). 0 = off — the output budget is M
    // and behavior is byte-identical to the uncapped path.
    // Ship default: kDefaultSummaryTokenCap (100).
    std::size_t summary_token_cap{kDefaultSummaryTokenCap};
};

// The outcome of one subtree summarization. `truncated` is true iff the final
// summary was hard-truncated (the second draft still exceeded the raw children total M) — the
// (E4) fallback, never a first choice.
struct SummarizeResult {
    // true iff the final summary was hard-truncated to fit the raw children total M
    bool truncated{false};
};

// Offset-aware subtree summarization (ADR-0001 §3 consequence; ADR-0005 §3 (Fb″);
// ADR-0006 §2) — the `re_summarize_subtree(P)` maintainer operation. Given an
// internal node P, it:
//
//   1. assembles the prompt from P's children's summaries plus, per child C with
//      ||fidelity(C)|| ≥ opts.epsilon, the top-k_anchor of C's PROPER descendants
//      ranked by the fidelity-corrected position score
//      cos(emb(X) + fidelity(X), fidelity(C)) (internal X gated strictly by
//      ||fidelity(X)|| < alpha·||fidelity(C)||; leaves always eligible);
//   2. calls the Target LLM (temperature 0.0, deterministic rewrite) at most TWICE:
//      accept the draft iff estimate_tokens(draft) ≤ M, the raw children total
//      Σ estimate_tokens(child.text): the (E4) draft-vs-budget comparison, the
//      correction line, and the hard-truncate floor (char limit 4·M + 3) all
//      key to M, so the Parent-Summary Size Constraint (summary ≤ M) is
//      mechanically guaranteed. opts.summary_token_cap, when engaged (> 0) and
//      smaller than M, replaces M only in the SOFT ask: system rule 5's length
//      limit and the budget line's requirement clause (B = min(M, cap));
//      children's texts are ALWAYS sent full (never truncated) and the budget
//      line's context clause keeps the raw M. Otherwise re-prompt once with a
//      correction line; if the second draft still exceeds M, hard-truncate it
//      to the longest prefix within M at the last whitespace/sentence boundary
//      (char limit 4·M + 3, truncated = true);
//   3. on success mutates P in place: P.text = final summary,
//      P.own_embedding = Embedding{embedder.embed(final)} (validated against
//      embedder.dim()), then recomputes fidelity/loss on the WHOLE tree via the
//      canonical `core::compute_fidelity_loss` (PD1, same rationale as insert_leaf).
//
// No persistence (P2): there is no TreeStore parameter — the caller persists.
//
// Implementation seam (Phase 2 split): summarize_subtree = summarize_draft — the
// READ-ONLY guards + prompt assembly + at most two LLM calls + (E4) truncation +
// final-draft embedding, declared in setr/maintain/summarize_draft.hpp —
// followed by commit_summarize(..., SummarizeDpScope::WholeTree), the post-success
// mutation + canonical whole-tree DP. The observable behavior — exceptions,
// messages, LLM call sequence, mutation order — is unchanged by the split.
//
// Contracts (fail fast, BEFORE any LLM call and before any mutation; on any throw
// the tree is left unmutated):
//   * P must exist; `Tree::node(P)` throws std::out_of_range (a std::logic_error
//     subclass) for a nonexistent id, and that propagates as-is.
//   * P must be internal (else std::logic_error) and have ≥ 1 child (else
//     std::logic_error).
//   * opts.k_anchor must be ≥ 1 (else std::invalid_argument);
//     opts.alpha must lie strictly in (0, 1) (else std::invalid_argument);
//     opts.epsilon must be ≥ 0 (else std::invalid_argument).
//   * embedder.dim() must be positive (else std::logic_error), and every child of P
//     plus every descendant reached by an anchor walk must carry a set,
//     ambient-dimension `own_embedding` and a computed fidelity of exactly
//     embedder.dim() components (else std::logic_error) — the stored-state design
//     decision (B) shared with insert_leaf.
//   * The raw children total M = Σ estimate_tokens(child.text) must be positive
//     (with ≥ 1 child the 1-token estimate floor already guarantees this); any
//     positive opts.summary_token_cap is a legal output budget — the cap can
//     never invalidate the input side (children are sent full regardless).
//   * Cyclic child pointers that would re-enter a walked subtree throw
//     std::logic_error (insert_leaf's cycle-guard style).
//   * embedder.embed(final).size() must equal embedder.dim() (else std::logic_error).
SummarizeResult summarize_subtree(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                                  const TargetLLM &llm, const SummarizeOptions &opts,
                                  setr::core::NodeId P);

}  // namespace setr::maintain
