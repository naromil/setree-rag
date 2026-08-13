#include "setr/maintain/summarize_subtree.hpp"

#include <utility>

#include "setr/maintain/summarize_draft.hpp"

namespace setr::maintain {

SummarizeResult summarize_subtree(setr::core::Tree &tree, const setr::core::Embedder &embedder,
                                  const TargetLLM &llm, const SummarizeOptions &opts,
                                  setr::core::NodeId P) {
    // Phase 1 — the READ-ONLY draft phase (summarize_draft): all guards, prompt
    // assembly, at most two LLM calls, (E4) hard truncation, and the final-draft
    // embedding. The tree is never mutated here; every throw leaves it untouched.
    SummarizeDraft draft = summarize_draft(tree, embedder, llm, opts, P);
    const bool truncated = draft.truncated;

    // Phase 2 — the post-success commit (commit_summarize): writes P.text and
    // P.own_embedding from the draft (moves), then recomputes fidelity/loss over
    // the WHOLE tree via the canonical `core::compute_fidelity_loss` (PD1, same
    // rationale as insert_leaf).
    commit_summarize(tree, P, std::move(draft), embedder.dim(), SummarizeDpScope::WholeTree);

    return SummarizeResult{truncated};
}

}  // namespace setr::maintain
