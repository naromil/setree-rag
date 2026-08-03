#pragma once

#include <cstddef>

#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/maintain/target_llm.hpp"

namespace tree_rag::maintain {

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
};

// The outcome of one subtree summarization. `truncated` is true iff the final
// summary was hard-truncated (the second draft still exceeded the budget M) — the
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
//      accept the draft iff estimate_tokens(draft) ≤ M where
//      M = Σ estimate_tokens(child.text); otherwise re-prompt once with a correction
//      line; if the second draft still exceeds M, hard-truncate it to the longest
//      prefix within M at the last whitespace/sentence boundary (truncated = true);
//   3. on success mutates P in place: P.text = final summary,
//      P.own_embedding = Embedding{embedder.embed(final)} (validated against
//      embedder.dim()), then recomputes fidelity/loss on the WHOLE tree via the
//      canonical `core::compute_fidelity_loss` (PD1, same rationale as insert_leaf).
//
// No persistence (P2): there is no TreeStore parameter — the caller persists.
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
//   * M = Σ estimate_tokens(child.text) must be positive (else std::logic_error).
//   * Cyclic child pointers that would re-enter a walked subtree throw
//     std::logic_error (insert_leaf's cycle-guard style).
//   * embedder.embed(final).size() must equal embedder.dim() (else std::logic_error).
SummarizeResult summarize_subtree(tree_rag::core::Tree& tree,
                                  const tree_rag::core::Embedder& embedder,
                                  const TargetLLM& llm,
                                  const SummarizeOptions& opts,
                                  tree_rag::core::NodeId P);

}  // namespace tree_rag::maintain
