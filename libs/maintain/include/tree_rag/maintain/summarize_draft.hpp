#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "tree_rag/core/embedder.hpp"
#include "tree_rag/core/tree.hpp"
#include "tree_rag/core/tree_node.hpp"
#include "tree_rag/maintain/summarize_subtree.hpp"
#include "tree_rag/maintain/target_llm.hpp"

namespace tree_rag::maintain {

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
// compute_fidelity_loss) or the subtree rooted at P (compute_subtree_fidelity_loss).
enum class SummarizeDpScope { WholeTree, Subtree };

// READ-ONLY over `tree`: all guards + prompt assembly + at most TWO LLM calls +
// (E4) hard truncation + embedding of the final draft. Never mutates the tree,
// never computes fidelity. Throws exactly as summarize_subtree does today (same
// messages); `tree` is const.
SummarizeDraft summarize_draft(const tree_rag::core::Tree& tree,
                               const tree_rag::core::Embedder& embedder,
                               const TargetLLM& llm,
                               const SummarizeOptions& opts,
                               tree_rag::core::NodeId P);

// The post-success commit: writes text + own_embedding into P (moves from draft),
// then recomputes fidelity/loss over the DP scope (WholeTree = canonical
// compute_fidelity_loss; Subtree = compute_subtree_fidelity_loss at P).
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
void commit_summarize(tree_rag::core::Tree& tree, tree_rag::core::NodeId P,
                      SummarizeDraft&& draft, std::size_t d_emb,
                      SummarizeDpScope scope);

}  // namespace tree_rag::maintain
