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
// maintenance path and the benchmark stub engage the same budget (the single
// shared-constant pattern the removed arity.hpp used).
inline constexpr std::size_t kDefaultSummaryTokenCap = 100;

// The ship-default cap on the INPUT context size: the combined count of children
// lines + anchor entries sent to the LLM. Distinct from the OUTPUT
// `summary_token_cap` (which bounds the summary the model is ASKED to write): this
// bounds how much of the tree the model is GIVEN. ONE constant shared by
// SummarizeOptions and any caller that wants the default.
inline constexpr std::size_t kDefaultMaxContextNodes = 100;

// Calibration knobs of the offset-aware summarizer (ADR-0005 §3). `epsilon` is
// the absolute per-child fidelity floor; a child whose ||fidelity|| is below it
// contributes no anchors. `k_anchor` is the anchor count per qualifying child
// (=3 v0 default). Epsilon is now a direct config value (calibration.epsilon),
// no baseline scaling.
struct SummarizeOptions {
    float epsilon{0.0F};      // absolute floor; ||fidelity(C)|| ≥ ε ⇒ C contributes anchors
    std::size_t k_anchor{3};  // top-k anchors per qualifying child
    // Soft OUTPUT budget (future-work item 12): when engaged (> 0) and smaller
    // than the children's SENT total M_sent (Σ estimate_tokens of the texts
    // actually sent — the raw M when no input truncation, the truncated total
    // under ADR-0017 §8), the summarizer is ASKED to output at most
    // `summary_token_cap` tokens — the optimistic ask B = min(M_sent, cap)
    // filling system rule 5's "≤ X tokens" length limit and the budget line's
    // requirement clause. SOFT ask only: the (E4) draft-vs-budget comparison,
    // the correction line, and the hard-truncate floor (char limit 4·M_sent + 3)
    // key to M_sent, never the cap — the cap itself never truncates inputs
    // (only the LLM context window does, ADR-0017 §8), and the budget line's
    // "children total ≈ M_sent" context clause keeps the sent total (only the
    // requirement clause states the ask). 0 = off — the output budget is M_sent
    // and behavior is byte-identical to the uncapped path.
    // Ship default: kDefaultSummaryTokenCap (100).
    std::size_t summary_token_cap{kDefaultSummaryTokenCap};
    // Caps the combined count of children lines + anchor entries sent to the LLM —
    // the INPUT context, distinct from the OUTPUT `summary_token_cap`. Assembly
    // keeps children first and drops anchor entries from the end, then children
    // from the end, to fit. Ship default: kDefaultMaxContextNodes (100).
    std::size_t max_context_nodes{kDefaultMaxContextNodes};
};

// The outcome of one subtree summarization. `truncated` is true iff the final
// summary was hard-truncated (the second draft still exceeded the sent children total M_sent) — the
// (E4) fallback, never a first choice.
struct SummarizeResult {
    // true iff the final summary was hard-truncated to fit the sent children total M_sent
    bool truncated{false};
};

// Offset-aware subtree summarization (ADR-0001 §3 consequence; ADR-0005 §3 (Fb″);
// ADR-0006 §2) — the `re_summarize_subtree(P)` maintainer operation. Given an
// internal node P, it:
//
//   1. assembles the prompt from P's children's summaries plus, per child C with
//      ||fidelity(C)|| ≥ opts.epsilon, the top-k_anchor of C's CHILDREN ranked by
//      cos(emb(X), fidelity(C)) — the RAW summary embedding of X, the exact
//      artifact whose text is injected as the anchor (no α-gate, no eligibility
//      filter; leaves and internal children compete alike);
//   2. calls the Target LLM (temperature 0.0, deterministic rewrite) at most TWICE:
//      accept the draft iff estimate_tokens(draft) ≤ M_sent, the SENT children
//      total Σ estimate_tokens of the texts actually sent (the raw M when no
//      input truncation, the truncated total under ADR-0017 §8): the (E4)
//      draft-vs-budget comparison, the correction line, and the hard-truncate
//      floor (char limit 4·M_sent + 3) all key to M_sent, so the
//      Parent-Summary Size Constraint (summary ≤ what was sent) is
//      mechanically guaranteed. opts.summary_token_cap, when engaged (> 0) and
//      smaller than M_sent, replaces M_sent only in the SOFT ask: system rule
//      5's length limit and the budget line's requirement clause
//      (B = min(M_sent, cap)). Children's texts are sent full UNLESS their
//      total exceeds the LLM context window (llm.context_window(), ADR-0017
//      §8), in which case they are hard-truncated in child creation order to
//      fit (greedy: full text until the budget is exhausted, the boundary
//      child truncated to the remaining budget, later children omitted) — the
//      arena is unchanged, only the texts SENT to the LLM are truncated, and
//      M becomes M_sent at every site that keys to it. Otherwise re-prompt
//      once with a correction line; if the second draft still exceeds M_sent,
//      hard-truncate it to the longest prefix within M_sent at the last
//      whitespace/sentence boundary (char limit 4·M_sent + 3, truncated =
//      true);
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
//     opts.epsilon must be ≥ 0 (else std::invalid_argument);
//     opts.max_context_nodes must be ≥ 1 (else std::invalid_argument).
//   * embedder.dim() must be positive (else std::logic_error), and every child of P
//     must carry a set, ambient-dimension `own_embedding` AND a computed fidelity
//     (else std::logic_error); every child of an ε-qualifying child reached by an
//     anchor search must carry a set, ambient-dimension `own_embedding` (else
//     std::logic_error) — the stored-state design decision (B) shared with
//     insert_leaf. Deep-descendant validation is no longer performed: only direct
//     children of P and direct children of ε-qualifying children are validated.
//   * The SENT children total M_sent = Σ estimate_tokens of the texts actually
//     sent must be positive: with ≥ 1 child the 1-token estimate floor already
//     guarantees this for the raw M, a context window too small to fit any
//     child text throws std::logic_error, and a tree whose children are all
//     still Empty (M_sent == 0 with every budget satisfied) throws the per-node
//     std::runtime_error the maintenance pass isolates. Any positive
//     opts.summary_token_cap is a legal output budget — the cap can never
//     invalidate the input side (only the LLM context window truncates inputs,
//     ADR-0017 §8).
//   * embedder.embed(final).size() must equal embedder.dim() (else std::logic_error).
SummarizeResult summarize_subtree(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                                  const TargetLLM &llm, const SummarizeOptions &opts,
                                  setr::core::NodeId P);

}  // namespace setr::maintain
