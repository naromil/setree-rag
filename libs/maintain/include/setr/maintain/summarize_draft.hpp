#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/maintain/summarize_subtree.hpp"
#include "setr/maintain/target_llm.hpp"

namespace setr::maintain {

// The read-only outcome of one summarization draft phase: the final text, whether
// it was hard-truncated, and the embedding of the final text (computed here,
// before any mutation, so an embedder contract violation throws with the tree
// unmutated).
struct SummarizeDraft {
    std::string text;
    bool truncated{false};
    std::vector<float> embedding;
};

// The DP recompute scope of the post-success commit: the whole tree (the canonical
// compute_fidelity_loss), the subtree rooted at P (compute_subtree_fidelity_loss),
// or Deferred — the commit writes P's text + own_embedding and recomputes NOTHING,
// leaving the caller to run one DP for the whole batch. Deferred is output-identical
// to WholeTree-per-commit provided no node's fidelity/loss is read between the
// deferred commits: fidelity/loss are a pure function of the tree's texts,
// own_embeddings and structure, so the final stored values do not depend on how many
// intermediate DP runs preceded the last one (see re_summarize_faithfulness_pass).
enum class SummarizeDpScope : std::uint8_t { WholeTree, Subtree, Deferred };

// READ-ONLY over `tree`: all guards + prompt assembly + at most TWO LLM calls +
// (E4) hard truncation + embedding of the final draft. Never mutates the tree,
// never computes fidelity. Throws exactly as summarize_subtree does today (same
// messages, plus the std::runtime_error for an all-Empty child set documented
// there); `tree` is const.
SummarizeDraft summarize_draft(const setr::core::Tree &tree, const setr::core::Embedder &embedder,
                               const TargetLLM &llm, const SummarizeOptions &opts,
                               setr::core::NodeId P);

// The post-success commit: writes text + own_embedding into P (moves from draft),
// then recomputes fidelity/loss over the DP scope (WholeTree = canonical
// compute_fidelity_loss; Subtree = compute_subtree_fidelity_loss at P; Deferred =
// no DP — the caller owns it and MUST run one before anything reads a
// fidelity/loss again).
// Precondition: draft.embedding.size() == d_emb (else std::logic_error, same
// message as today).
//
// Subtree-scope staleness contract: SummarizeDpScope::Subtree recomputes ONLY
// P's subtree, so every node OUTSIDE it — including P's ancestors — keeps its
// current fidelity/loss values, which are STALE once P's own_embedding changed
// (the ancestor values were computed from P's old summary). A later pass must
// refresh them. Subtree is therefore only correct when every node the NEXT
// computation reads lies inside a committed subtree — e.g. per-level parallel
// commits in build_tree, where each level's commits refresh exactly what the
// next level's anchor walk and DP read. Outside that discipline, prefer
// SummarizeDpScope::WholeTree.
//
// Deferred-scope staleness contract: SummarizeDpScope::Deferred leaves the WHOLE
// tree stale after the write; the caller must run one
// core::compute_fidelity_loss(tree, d_emb) after its last deferred commit and
// before any consumer reads fidelity/loss (drafts, gates, persistence).
void commit_summarize(setr::core::Tree &tree, setr::core::NodeId P, SummarizeDraft &&draft,
                      std::size_t d_emb, SummarizeDpScope scope);

}  // namespace setr::maintain
