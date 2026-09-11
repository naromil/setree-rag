#include "setr/maintain/summarize_draft.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "detail/text_util.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tokens.hpp"

namespace setr::maintain {

using namespace setr::maintain::detail;

namespace {

using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

// (ADR-0017 §8) The fixed token reserve for the per-child framing, anchor blocks,
// and budget line when the children TEXTS are hard-truncated to fit the LLM
// context window. The window is the TOTAL input (system + user + output); the
// children texts are truncated to fit (context_window - system_prompt - this
// reserve). 256 tokens is a generous fixed allowance for the "Child N: " lines,
// anchor blocks, and the budget line — an approximation, documented as such.
constexpr std::size_t kContextFramingOverheadTokens = 256;

[[noreturn]] void malformed(const std::string &message) {
    throw std::logic_error(message);
}

// A node whose own_embedding is missing/wrong-dimension is unrepresentable in the
// fidelity arithmetic (design decision (B): every embedding is read from stored
// state). Reject it the moment it would participate in any computation — mirrors
// insert_leaf's boundary check.
void require_own_embedding(const Node &node, std::size_t d_emb, const char *role) {
    if (node.own_embedding.values.empty()) {
        malformed(std::string("summarize_subtree: ") + role + " id=" + std::to_string(node.id) +
                  " has an unset (empty) own_embedding; cannot score or summarize it");
    }
    if (node.own_embedding.values.size() != d_emb) {
        malformed(std::string("summarize_subtree: ") + role + " id=" + std::to_string(node.id) +
                  " own_embedding dimension " + std::to_string(node.own_embedding.values.size()) +
                  " != d_emb=" + std::to_string(d_emb));
    }
}

// The L2 norm of a node's stored fidelity, demanding the ambient dimension so an
// empty/uncomputed fidelity is caught instead of silently treated as zero — mirrors
// insert_leaf's fidelity-norm check.
float fidelity_norm(const Node &node, std::size_t d_emb) {
    if (node.fidelity.size() != d_emb) {
        malformed(std::string("summarize_subtree: node id=") + std::to_string(node.id) +
                  " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                  " (got " + std::to_string(node.fidelity.size()) + ")");
    }
    float norm_sq = 0.0F;
    for (const float v : node.fidelity) {
        norm_sq += v * v;
    }
    return std::sqrt(norm_sq);
}

// One anchor candidate for child C: `id` plus its score cos(emb(X), fidelity(C))
// — the RAW summary embedding of X, the exact artifact whose text is injected as
// the anchor (ADR-0005 §3).
struct Anchor {
    NodeId id = 0;
    float score = 0.0F;
};

// (Fb″) anchor search (ADR-0005 §3): for child C, rank C's CHILDREN X — leaves and
// internal children alike, no eligibility filter — by cos(emb(X), fidelity(C)): the
// RAW summary embedding of X, the exact artifact whose text is injected as the
// anchor. Scoring by the injected summary removes the score/inject mismatch of the
// old corrected-position design (which ranked by emb(X)+fidelity(X) but injected
// X.text) and makes the α-gate redundant — a lossy node's drift is now ranked
// directly by the summary that reaches the LLM. The top `opts.k_anchor` candidates
// by score are emitted, ties broken by lower arena id (deterministic).
//
// Validation: every child X must carry a set, ambient-dimension own_embedding (else
// std::logic_error) — its summary embedding is the score. C's fidelity is validated
// by the caller (build_user_content's fidelity_norm) before this is reached.
void collect_anchors(const Tree &tree, NodeId child_id, std::size_t d_emb,
                     const SummarizeOptions &opts, std::vector<Anchor> &out) {
    const Node &child = tree.node(child_id);
    const Embedding child_fid{child.fidelity};

    std::vector<Anchor> candidates;
    candidates.reserve(child.child_ids.size());
    for (const NodeId x_id : child.child_ids) {
        const Node &x = tree.node(x_id);
        require_own_embedding(x, d_emb, "anchor candidate");
        candidates.push_back(Anchor{x_id, cosine_similarity(x.own_embedding, child_fid)});
    }

    // Top-k by score; ties -> lower arena id first (deterministic).
    std::sort(candidates.begin(), candidates.end(), [](const Anchor &a, const Anchor &b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.id < b.id;
    });
    const std::size_t keep = std::min(opts.k_anchor, candidates.size());
    out.assign(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(keep));
}

// The effective OUTPUT budget: the soft ask B = min(M_sent, cap) when the cap is
// engaged (> 0) and smaller than M_sent, else M_sent (future-work item 12). Shared
// by build_user_content (the budget line's requirement clause) and summarize_draft
// (system rule 5) so the two always agree on the ask.
std::size_t effective_output_budget(std::size_t m_sent, const SummarizeOptions &opts) {
    return opts.summary_token_cap > 0 && opts.summary_token_cap < m_sent ? opts.summary_token_cap
                                                                         : m_sent;
}

// The assembled user message plus the SENT children total M_sent AFTER the node cap
// (opts.max_context_nodes) has dropped children from the end — the value the budget
// line and the (E4) machinery must key to, so the caller uses `m_sent`, never the
// pre-cap total.
struct UserContent {
    std::string text;
    std::size_t m_sent{0};
};

// (C1) Assembles the user message: one labeled summary line per child of P —
//   Child <n>: <C.text>                     (n = 1-based index)
// — plus, per child whose ||fidelity(C)|| ≥ opts.epsilon, the anchor block
//   (epsilon now gates the ANGULAR drift norm ‖m̂−ŝ‖ = 2·sin(θ/2) ∈ [0,2] — purely
//   directional, not L2 drift)
//   Anchors for child <n>: <t1>; <t2>; <t3>
// built from the top-k (Fb″) walk, and the budget line. `m_sent` is the SENT
// children total (Σ estimate_tokens of the texts actually sent — the raw total
// M when no input truncation, or the truncated total M_sent under ADR-0017 §8)
// — the budget line's informative context clause "children total ≈ m_sent",
// describing the SOURCE size; `output_budget` is the EFFECTIVE output budget
// (m_sent, or opts.summary_token_cap when engaged and smaller) — the
// REQUIREMENT clause "your summary must be ≤ output_budget" and system rule 5's
// length limit, the SOFT ask only: the (E4) machinery keys to `m_sent`, never
// to output_budget. A soft output budget never truncates inputs and never
// rewrites the children-total clause; with the cap disengaged output_budget ==
// m_sent and the line is byte-identical to the pre-cap wording. A child with no
// qualifying descendants emits no anchor block; leaves appear ONLY as anchors
// (full subtrees are never dumped).
//
// `truncated_child_texts`, when non-null, holds the per-child texts to send in
// child_ids order (the input-truncation copies, ADR-0017 §8); a child whose
// truncated text is EMPTY was omitted by the truncation and its line (and
// anchors) are skipped entirely — the summary only needs to cover what was
// sent. When null, every child's stored text is sent in full.
//
// The node cap (opts.max_context_nodes) bounds the combined count of children
// lines + anchor entries. Children take priority: each child line is one entry,
// each anchor entry one entry; anchor entries are dropped from the end first,
// then children from the end, to fit. The returned `m_sent` is recomputed over
// the children actually kept, so the budget line and the (E4) machinery key to
// the true sent total.
// The (C1) children walk shared by build_user_content and the anchor-token
// overhead estimate: applies the node cap (children first, anchor entries
// dropped from the end) and the epsilon anchor gate, using
// `truncated_child_texts` (when non-null) as the per-child text source. The two
// call sites pass the SAME pointer they use today — build_user_content passes
// the real truncation, the overhead estimate passes nullptr and walks the
// stored texts — so each site keeps its current arithmetic exactly (the
// estimate deliberately accounts pre-truncation texts; that divergence is
// preserved, not "fixed", by this sharing).
template <typename Fn>
void walk_children_with_anchors(const Tree &tree, NodeId P, std::size_t d_emb,
                                const SummarizeOptions &opts,
                                const std::vector<std::string> *truncated_child_texts, Fn &&visit) {
    const Node &p = tree.node(P);

    // First pass: count the non-empty children (the ones that would be sent) so the
    // node cap can keep children first and size the anchor budget from the remainder.
    // Children take priority over anchors: keep min(C, cap) children, then fill the
    // leftover entries with the earliest anchors (dropping anchors from the end).
    std::size_t non_empty = 0;
    {
        std::size_t i = 0;
        for (const NodeId child_id : p.child_ids) {
            const std::string &text = (truncated_child_texts != nullptr)
                                          ? (*truncated_child_texts)[i]
                                          : tree.node(child_id).text;
            ++i;
            if (!text.empty()) {
                ++non_empty;
            }
        }
    }
    const std::size_t keep_children = std::min(non_empty, opts.max_context_nodes);
    std::size_t anchor_budget = opts.max_context_nodes - keep_children;

    std::size_t n = 1;  // 1-based index of the next child line
    std::size_t i = 0;  // index into truncated_child_texts (parallel to child_ids)
    for (const NodeId child_id : p.child_ids) {
        const Node &child = tree.node(child_id);
        const std::string &child_text =
            (truncated_child_texts != nullptr) ? (*truncated_child_texts)[i] : child.text;
        ++i;
        if (child_text.empty()) {
            continue;  // omitted by input truncation (ADR-0017 §8) — not a context entry
        }
        if (n > keep_children) {
            break;  // node cap: drop this and all remaining children from the end
        }
        require_own_embedding(child, d_emb, "child");
        const float child_fid_norm = child.is_leaf ? 0.0F : fidelity_norm(child, d_emb);
        std::vector<Anchor> anchors;
        if (child_fid_norm >= opts.epsilon && anchor_budget > 0) {
            collect_anchors(tree, child_id, d_emb, opts, anchors);
            const std::size_t take = std::min(anchor_budget, anchors.size());
            anchors.resize(take);
            anchor_budget -= take;
        }
        visit(child_id, n, child_text, anchors);
        ++n;
    }
}

UserContent build_user_content(const Tree &tree, NodeId P, std::size_t d_emb,
                               const SummarizeOptions &opts,
                               const std::vector<std::string> *truncated_child_texts) {
    std::string content;
    std::size_t m_sent = 0;
    walk_children_with_anchors(tree, P, d_emb, opts, truncated_child_texts,
                               [&](NodeId, std::size_t n, const std::string &child_text,
                                   const std::vector<Anchor> &anchors) {
                                   m_sent += setr::core::estimate_tokens(child_text);
                                   content +=
                                       "Child " + std::to_string(n) + ": " + child_text + "\n";
                                   if (!anchors.empty()) {
                                       content += "Anchors for child " + std::to_string(n) + ": ";
                                       for (std::size_t k = 0; k < anchors.size(); ++k) {
                                           if (k > 0) {
                                               content += "; ";
                                           }
                                           content += tree.node(anchors[k].id).text;
                                       }
                                       content += "\n";
                                   }
                               });
    const std::size_t output_budget = effective_output_budget(m_sent, opts);
    content += "Budget: children total \u2248 " + std::to_string(m_sent) +
               " tokens; your summary must be \u2264 " + std::to_string(output_budget) +
               " tokens.\n";
    return UserContent{std::move(content), m_sent};
}

// The system message: the 5 locked summarization rules. Structure locked by the
// offset-aware template (ADR-0005 §3); wording is an internal constant. Rule 5's
// token limit is filled with the concrete OUTPUT budget (the sent children total
// M_sent, or opts.summary_token_cap when engaged and smaller).
std::string build_system_prompt(std::size_t output_budget) {
    return "You are the tree-maintenance summarizer for a hierarchical knowledge "
           "base. Given the summaries of the children of one parent node — and, for "
           "some children, anchors naming concrete facts those children's summaries "
           "under-represent — write the parent node's new summary.\n"
           "Rules:\n"
           "1. Cover every child's content; nothing any child states may be omitted.\n"
           "2. For any child with anchors, the summary must account for the anchored "
           "content: that child's summary under-represents those facts, so reflect "
           "them in the new summary.\n"
           "3. Write a synthetic and representative rewrite of all the children's content, "
           "not a verbatim restatement.\n"
           "4. Invent no facts that are not supported by the given content. Conservative "
           "ones are better than wrong ones, which lead the algorithm to the children.\n"
           "5. Length: the summary must be no more than " +
           std::to_string(output_budget) + " tokens.";
}

// The (E4) correction line sent as a NEW user message on the ONE re-prompt (the
// first draft is already in context as the preceding assistant message): the draft
// measured X tokens against the sent children total M_sent.
std::string build_correction_line(std::size_t draft_tokens, std::size_t m) {
    return "Your previous summary was " + std::to_string(draft_tokens) + " tokens; the limit is " +
           std::to_string(m) + ". Rewrite it to be at most " + std::to_string(m) +
           " tokens, keeping the same coverage.";
}

// (E4) deterministic hard truncation, applied only when the draft exceeds the
// sent children total M_sent — the caller passes M_sent as `budget`: the longest prefix of
// `draft` whose token estimate stays ≤ budget, cut at the last
// whitespace/sentence boundary before the limit (no ellipsis).
// estimate_tokens(p) = max(1, p.size()/4) ≤ budget holds exactly while
// p.size() ≤ 4·budget + 3, so 4·budget + 3 is the hard character limit; the cut
// prefers the last boundary (whitespace or sentence punctuation) strictly before
// it, falling back to the raw limit cut when the draft has no boundary at all.
// Trailing whitespace left by a boundary cut is trimmed — trimming never
// increases the token estimate.
std::string hard_truncate(std::string_view draft, std::size_t budget) {
    const std::size_t hard_limit = std::min(4 * budget + 3, draft.size());
    std::size_t cut = hard_limit;  // fallback: raw cut at the limit (mid-word)
    for (std::size_t i = 0; i < hard_limit; ++i) {
        const char c = draft[i];
        if (std::isspace(static_cast<unsigned char>(c)) || c == '.' || c == '!' || c == '?') {
            cut = i + 1;
        }
    }
    std::string result(draft.substr(0, cut));
    while (!result.empty() && std::isspace(static_cast<unsigned char>(result.back()))) {
        result.pop_back();
    }
    return result;
}

}  // namespace

SummarizeDraft summarize_draft(const Tree &tree, const setr::core::Embedder &embedder,
                               const TargetLLM &llm, const SummarizeOptions &opts, NodeId P) {
    // Guard clauses, before any LLM call or tree mutation.

    // P must exist: Tree::node(P) throws std::out_of_range (a std::logic_error
    // subclass) for a nonexistent id — propagated as-is (documented in the header).
    const Node &p = tree.node(P);
    if (p.is_leaf) {
        malformed("summarize_subtree: P id=" + std::to_string(P) +
                  " is a leaf; only internal nodes carry summaries");
    }
    if (p.child_ids.empty()) {
        malformed("summarize_subtree: P id=" + std::to_string(P) +
                  " has no children; nothing to summarize");
    }
    if (opts.k_anchor == 0) {
        throw std::invalid_argument("summarize_subtree: opts.k_anchor must be >= 1");
    }
    if (opts.epsilon < 0.0F) {
        throw std::invalid_argument("summarize_subtree: opts.epsilon must be >= 0");
    }
    if (opts.max_context_nodes == 0) {
        throw std::invalid_argument("summarize_subtree: opts.max_context_nodes must be >= 1");
    }
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("summarize_subtree: embedder.dim() must be positive");
    }

    // Every child of P must carry a set, ambient-dimension own_embedding and a
    // computed fidelity (stored-state design decision (B)); their token budget
    // M_raw is summed in the same boundary pass. estimate_tokens floors at 1, so
    // with ≥ 1 child M_raw is already positive — the M_raw == 0 guard below is
    // belt-and-braces.
    std::size_t m_raw = 0;
    for (const NodeId child_id : p.child_ids) {
        const Node &child = tree.node(child_id);
        require_own_embedding(child, d_emb, "child");
        if (!child.is_leaf) {
            (void)fidelity_norm(child, d_emb);
        }
        m_raw += setr::core::estimate_tokens(child.text);
    }
    if (m_raw == 0) {
        malformed("summarize_subtree: children token budget M is zero");
    }

    // (ADR-0017 §8) Input truncation: when the children's total tokens exceed the
    // LLM context window, hard-truncate the children TEXTS (the inputs) to fit —
    // greedy in child creation order: full text until the budget is exhausted,
    // the boundary child truncated to the remaining budget, later children
    // omitted. The ARENA is unchanged: only the texts SENT to the LLM are
    // truncated. M_sent (the truncated total) replaces M_raw at every site that
    // keys to it (budget line, (E4) comparison, correction line, hard-truncate
    // floor, output_budget). When the window is SIZE_MAX (the default for every
    // stub) or the full input fits, M_sent == M_raw and behavior is byte-identical
    // to the pre-truncation path.
    std::size_t m_sent = m_raw;
    std::vector<std::string> truncated_child_texts;
    const std::size_t context_window = llm.context_window();
    if (context_window != std::numeric_limits<std::size_t>::max()) {
        // Reserve space for the system prompt + per-child framing/anchor/budget
        // overhead. The system prompt is estimated with the RAW M_raw as the
        // budget number — the concrete output_budget differs by < 1 token's
        // worth of digits, so the estimate is stable. The children texts are
        // truncated to fit (context_window - overhead). The fixed 256-token
        // framing reserve does not cover anchor payloads (full deep-descendant
        // texts, up to max_context_nodes entries), so anchor tokens must be
        // counted in overhead or the prompt can systematically exceed
        // context_window despite the truncation promise.
        std::size_t anchor_tokens = 0;
        {
            // The node-cap + epsilon-gated anchor walk over the STORED texts
            // (nullptr = pre-truncation accounting, exactly as before): the
            // overhead estimate deliberately does not see truncated_child_texts
            // — that divergence is preserved (see walk_children_with_anchors).
            walk_children_with_anchors(
                tree, P, d_emb, opts, nullptr,
                [&](NodeId, std::size_t, const std::string &, const std::vector<Anchor> &anchors) {
                    for (const Anchor &a : anchors) {
                        anchor_tokens += setr::core::estimate_tokens(tree.node(a.id).text);
                    }
                });
        }
        const std::size_t overhead = setr::core::estimate_tokens(build_system_prompt(m_raw)) +
                                     kContextFramingOverheadTokens + anchor_tokens;
        const std::size_t children_budget =
            (context_window > overhead) ? (context_window - overhead) : 0;
        if (m_raw > children_budget) {
            std::size_t remaining = children_budget;
            for (const NodeId child_id : p.child_ids) {
                const std::string &text = tree.node(child_id).text;
                if (remaining == 0) {
                    truncated_child_texts.emplace_back();  // omitted
                    continue;
                }
                const std::size_t child_tokens = setr::core::estimate_tokens(text);
                if (child_tokens <= remaining) {
                    truncated_child_texts.push_back(text);  // full
                    remaining -= child_tokens;
                } else {
                    truncated_child_texts.push_back(hard_truncate(text, remaining));  // boundary
                    remaining = 0;
                }
            }
            m_sent = 0;
            for (const std::string &text : truncated_child_texts) {
                if (!text.empty()) {
                    m_sent += setr::core::estimate_tokens(text);
                }
            }
            if (m_sent == 0) {
                malformed("summarize_subtree: LLM context window is too small to fit any "
                          "child text (context_window=" +
                          std::to_string(context_window) + ")");
            }
        }
    }

    // Context assembly (C1) — children summaries + ε-gated anchors ONLY, bounded by
    // the node cap (opts.max_context_nodes). The anchor walks validate every
    // descendant they touch; all of this happens before any LLM call, so a malformed
    // tree throws with the tree unmutated. The node cap may drop children from the
    // end, so the returned M_sent (the sent children total after the cap) replaces
    // the pre-cap total at every site that keys to it — the budget line (built
    // inside build_user_content) and the (E4) machinery below.
    const UserContent user = build_user_content(
        tree, P, d_emb, opts, truncated_child_texts.empty() ? nullptr : &truncated_child_texts);
    m_sent = user.m_sent;

    // Degenerate guard: the M_raw check above keys to estimate_tokens over EVERY
    // child (floored at 1), while every use below (the budget line's requirement
    // clause, the (E4) comparison, the hard-truncate floor) keys to the SENT total
    // M_sent, which counts only children with non-empty text. When every child is
    // still an Empty node — e.g. all its children's drafts failed earlier in the
    // same pass — M_sent is 0, so the ask would be "≤ 0 tokens", the (E4) size
    // check would fire unconditionally, and hard_truncate would commit a
    // ≤3-character fragment as P's summary. Fail the draft instead: the pass
    // counts the error and P is left untouched (Empty, retried next pass).
    if (m_sent == 0) {
        throw std::runtime_error("summarize_subtree: no children with content to summarize");
    }

    // (C1-cap) Soft OUTPUT budget (future-work item 12): opts.summary_token_cap
    // is an ASK, not an input truncation. Children are sent full (or truncated
    // only by the context window, ADR-0017 §8, or dropped by the node cap) and
    // the budget line's context clause keeps the SENT children total M_sent while
    // its REQUIREMENT clause states the EFFECTIVE output budget (see
    // build_user_content). The cap is SOFT-ONLY: it shapes system rule 5 and the
    // budget line's requirement clause, but the (E4) enforcement — the
    // draft-vs-M_sent comparison, the correction line, and the hard-truncate
    // floor 4·M_sent + 3 — keys to the sent children total M_sent, never to the
    // cap, so the cap can never fire a re-prompt or a truncation. When engaged
    // (cap > 0) and smaller than M_sent, the cap replaces M_sent as the output
    // budget the model is ASKED for. With cap = 0 or cap ≥ M_sent the output
    // budget IS M_sent: byte-identical to the uncapped behavior.
    const std::size_t output_budget = effective_output_budget(m_sent, opts);

    // (E4)/(14) Draft production with at most TWO LLM calls, keyed to the SENT
    // children total M_sent (Σ estimate_tokens of the texts actually sent —
    // the raw M when no input truncation, the truncated total under ADR-0017
    // §8): a draft is "over budget" exactly when estimate_tokens(draft) >
    // M_sent, whatever the soft cap. There is NO wire cap: the client never
    // sends max_tokens (ADR-0011 amendment), so the endpoint always returns a
    // complete answer and the ALGORITHM is the only truncator. A reasoning
    // model's thinking (reasoning_content) is unbounded and never counted — it
    // is captured for wire fidelity and diagnostics (ChatResult.reasoning) but
    // is NEVER used as summary text: content is the ONLY summary source,
    // thinking is not a draft, and harvesting it would commit degenerate
    // reasoning artifacts. The cap (summary_token_cap) is SOFT-ONLY: it stays
    // in system rule 5 and the budget line's requirement clause as the
    // optimistic ask, but it never keys the (E4) comparison, the correction
    // line, or the hard-truncate floor — all of which key to M_sent, the shared
    // measure of the Parent-Summary Size Constraint (PART 1). When the first
    // response's content is blank, the call is retried ONCE with an IDENTICAL
    // request (same messages, no bound to raise); never more than two calls
    // total. An over-M_sent FIRST-call draft triggers one (E4) corrective
    // re-prompt — and if that re-prompt comes back fully blank, the FIRST draft
    // is hard-truncated instead: an over-M_sent but recoverable draft is never
    // silently erased by an empty commit (still two calls, still no throw). An
    // over-M_sent retry text goes straight to deterministic hard truncation at
    // the 4·M_sent + 3 floor (no third call). If both calls still come back
    // blank, the residual empty draft is committed — deliberately, WITHOUT
    // throwing (the explicit no-fail-loud override for this residual case), so
    // a maintenance pass survives a model that keeps thinking. temperature 0.0:
    // a deterministic maintenance rewrite.
    ChatParams params;
    params.temperature = 0.0F;
    params.messages = {ChatMessage{"system", build_system_prompt(output_budget)},
                       ChatMessage{"user", user.text}};

    SummarizeDraft draft;
    draft.text = llm.complete(params).content;
    if (is_blank(draft.text)) {
        // (14) The first response carried no summary at all: retry ONCE with an
        // identical request (same messages, no bound to raise) — the wire never
        // truncates, so a blank first response is a model stall, not a saturated
        // cap. No correction line. A retried text still over budget goes
        // straight to hard truncation; a still-blank text commits as-is (no
        // throw).
        draft.text = llm.complete(params).content;
        if (setr::core::estimate_tokens(draft.text) > m_sent) {
            draft.text = hard_truncate(draft.text, m_sent);
            draft.truncated = true;
        }
    } else if (setr::core::estimate_tokens(draft.text) > m_sent) {
        // (E4) Re-prompt ONCE with the same child/anchor content plus the
        // correction line; never more than 2 LLM calls total. The blank-content
        // retry fires ONLY on a blank first response, so it and this corrective
        // re-prompt are mutually exclusive — call 1 plus either the retry or
        // this re-prompt, never both. The re-prompt's content passes the same
        // blank check and size check; a fully-blank re-prompt falls back to
        // hard-truncating the FIRST draft — never an empty commit that silently
        // erases P's existing over-M_sent-but-truncatable draft, and never a
        // third call.
        //
        // Prompt-cache friendly (ADR-0012): the re-prompt appends the first draft
        // as an ASSISTANT message and the correction line as a NEW USER message —
        // call2 = [system, user, assistant(first_draft), user(reminder)] — so the
        // [system, user] prefix is byte-identical to call1 and the endpoint can
        // serve call2 from cache. The user message is never mutated.
        const std::string first_draft = draft.text;
        params.messages.push_back(ChatMessage{"assistant", first_draft});
        params.messages.push_back(ChatMessage{
            "user", build_correction_line(setr::core::estimate_tokens(draft.text), m_sent)});
        draft.text = llm.complete(params).content;
        if (is_blank(draft.text)) {
            draft.text = hard_truncate(first_draft, m_sent);
            draft.truncated = true;
        } else if (setr::core::estimate_tokens(draft.text) > m_sent) {
            draft.text = hard_truncate(draft.text, m_sent);
            draft.truncated = true;
        }
    }

    // (S1/S2-b) Embed the final summary BEFORE any mutation so an embedder contract
    // violation throws with the tree unmutated — the size validation is the commit
    // phase's precondition (commit_summarize checks draft.embedding.size() == d_emb
    // with the same message as the pre-split code).
    draft.embedding = embedder.embed(draft.text);

    return draft;
}

void commit_summarize(Tree &tree, NodeId P, SummarizeDraft &&draft, std::size_t d_emb,
                      SummarizeDpScope scope) {
    // Precondition (post-LLM boundary check, same message as pre-split): the draft
    // embedding must match the ambient dimension — an embedder contract violation
    // throws BEFORE any mutation.
    require_embed_dim(draft.embedding.size(), d_emb, "summarize_subtree");

    // (S1/S2-b) Post-success mutation — only after a fully successful final draft.
    Node &p = tree.node(P);
    p.text = std::move(draft.text);
    p.own_embedding = Embedding{std::move(draft.embedding)};

    // (PD1) Propagate via the canonical DP recompute over the requested scope:
    // the whole tree (compute_fidelity_loss) or P's subtree
    // (compute_subtree_fidelity_loss) — one tested copy of the ADR-0003 §3-§4
    // recurrence either way. Deferred writes nothing: the caller runs one
    // whole-tree DP after its batch (see the header's staleness contract).
    if (scope == SummarizeDpScope::WholeTree) {
        setr::core::compute_fidelity_loss(tree, d_emb);
    } else if (scope == SummarizeDpScope::Subtree) {
        setr::core::compute_subtree_fidelity_loss(tree, P, d_emb);
    }
}

}  // namespace setr::maintain
