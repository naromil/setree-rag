#pragma once

#include <cstddef>

#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/maintain/target_llm.hpp"

namespace tree_rag::maintain {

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
    float epsilon{0.0F};        // α₁ · fidelity_baseline; ||fidelity(C)|| ≥ ε ⇒ C contributes anchors
    std::size_t k_anchor{3};    // top-k anchors per qualifying child
    float alpha{0.5F};          // own-fidelity gate for internal anchor candidates
    // Soft OUTPUT budget (future-work item 12): when engaged (> 0) and smaller
    // than the children's raw total M = Σ estimate_tokens(child.text), the
    // summarizer is ASKED to output at most `summary_token_cap` tokens — the
    // system prompt's "≤ X tokens" rule, the (E4) draft-vs-budget comparison,
    // the correction line, and the hard-truncate character limit 4·cap + 3 all
    // key to it. It is NOT a hard limit and NEVER truncates inputs: children's
    // texts are sent full, and the Budget line keeps the raw M. 0 = off — the
    // output budget is M and behavior is byte-identical to the uncapped path.
    // Ship default: kDefaultSummaryTokenCap (100).
    std::size_t summary_token_cap{kDefaultSummaryTokenCap};
};

// The outcome of one subtree summarization. `truncated` is true iff the final
// summary was hard-truncated (the second draft still exceeded the output budget) — the
// (E4) fallback, never a first choice.
struct SummarizeResult {
    bool truncated{false};      // true iff final summary was hard-truncated to fit the budget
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
//      accept the draft iff estimate_tokens(draft) ≤ B where B is the OUTPUT
//      budget: the children's raw total M = Σ estimate_tokens(child.text),
//      except that opts.summary_token_cap — when engaged (> 0) and smaller than
//      M — replaces M as B. The cap is SOFT: children's texts are ALWAYS sent
//      full (never truncated) and the Budget line keeps the raw M; only the
//      output ask changes. Otherwise re-prompt once with a correction line; if
//      the second draft still exceeds B, hard-truncate it to the longest prefix
//      within B at the last whitespace/sentence boundary (char limit 4·B + 3,
//      truncated = true);
//   3. on success mutates P in place: P.text = final summary,
//      P.own_embedding = Embedding{embedder.embed(final)} (validated against
//      embedder.dim()), then recomputes fidelity/loss on the WHOLE tree via the
//      canonical `core::compute_fidelity_loss` (PD1, same rationale as insert_leaf).
//
// No persistence (P2): there is no TreeStore parameter — the caller persists.
//
// Implementation seam (Phase 2 split): summarize_subtree = summarize_draft — the
// READ-ONLY guards + prompt assembly + at most two LLM calls + (E4) truncation +
// final-draft embedding, declared in tree_rag/maintain/summarize_draft.hpp —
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
SummarizeResult summarize_subtree(tree_rag::core::Tree& tree,
                                  const tree_rag::core::Embedder& embedder,
                                  const TargetLLM& llm,
                                  const SummarizeOptions& opts,
                                  tree_rag::core::NodeId P);

}  // namespace tree_rag::maintain
