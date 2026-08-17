#include "setr/maintain/summarize_draft.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/tokens.hpp"

namespace setr::maintain {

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

// One anchor candidate found by the (Fb″) subtree walk: `id` plus its
// fidelity-corrected position score cos(emb(X) + fidelity(X), fidelity(C)).
struct Anchor {
    NodeId id = 0;
    float score = 0.0F;
};

// (Fb″) subtree anchor search (ADR-0005 §3; ADR-0006 §2b-§2c): walk every PROPER
// descendant X of child C — internal nodes AND leaves, C itself excluded — and rank
// the eligible ones by cos(emb(X) + fidelity(X), fidelity(C)), where emb(X) +
// fidelity(X) is X's fidelity-corrected position (the approximate centroid of X's
// own leaves, ADR-0003 §3). An internal X is eligible only while its own drift is
// STRICTLY below the α-gate, ||fidelity(X)|| < alpha·||fidelity(C)||; leaves always
// pass (their fidelity is zero). The top `opts.k_anchor` candidates by score are
// emitted, ties broken by lower arena id (deterministic).
//
// The walk doubles as the validation pass for the whole subtree: every descendant
// must carry a set, ambient-dimension own_embedding and a computed fidelity (else
// std::logic_error), and a cyclic child pointer that would re-enter the walked
// subtree throws std::logic_error (insert_leaf's cycle-guard style).
void collect_anchors(const Tree &tree, NodeId child_id, std::size_t d_emb,
                     const SummarizeOptions &opts, std::vector<Anchor> &out) {
    const Node &child = tree.node(child_id);
    const float child_fid_norm = fidelity_norm(child, d_emb);

    std::set<NodeId> visited;
    visited.insert(child_id);  // a child pointer back onto C is a cycle, not a descendant
    std::vector<NodeId> stack(child.child_ids.begin(), child.child_ids.end());

    std::vector<Anchor> candidates;
    while (!stack.empty()) {
        const NodeId id = stack.back();
        stack.pop_back();
        if (!visited.insert(id).second) {
            malformed("summarize_subtree: cyclic child pointer — anchor walk would "
                      "re-visit id=" +
                      std::to_string(id));
        }
        const Node &x = tree.node(id);
        require_own_embedding(x, d_emb, "anchor candidate");
        const float x_fid_norm = fidelity_norm(x, d_emb);

        // α-gate (STRICT): an internal X whose own drift is comparable to the child's
        // cannot honestly represent that subtree; leaves always pass.
        const bool eligible = x.is_leaf || (x_fid_norm < opts.alpha * child_fid_norm);
        if (eligible) {
            Embedding corrected{x.own_embedding.values};
            for (std::size_t k = 0; k < d_emb; ++k) {
                corrected.values[k] += x.fidelity[k];
            }
            const Embedding child_fid{child.fidelity};
            candidates.push_back(Anchor{id, cosine_similarity(corrected, child_fid)});
        }
        for (const NodeId grandchild : x.child_ids) {
            stack.push_back(grandchild);
        }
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

// (C1) Assembles the user message: one labeled summary line per child of P —
//   Child <n>: <C.text>                     (n = 1-based index)
// — plus, per child whose ||fidelity(C)|| ≥ opts.epsilon, the anchor block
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
std::string build_user_content(const Tree &tree, NodeId P, std::size_t d_emb,
                               const SummarizeOptions &opts, std::size_t m_sent,
                               std::size_t output_budget,
                               const std::vector<std::string> *truncated_child_texts) {
    const Node &p = tree.node(P);
    std::string content;
    std::size_t n = 1;
    std::size_t i = 0;  // index into truncated_child_texts (parallel to child_ids)
    for (const NodeId child_id : p.child_ids) {
        const Node &child = tree.node(child_id);
        const std::string &child_text =
            (truncated_child_texts != nullptr) ? (*truncated_child_texts)[i] : child.text;
        ++i;
        if (child_text.empty()) {
            continue;  // omitted by input truncation (ADR-0017 §8)
        }
        require_own_embedding(child, d_emb, "child");
        const float child_fid_norm = fidelity_norm(child, d_emb);

        content += "Child " + std::to_string(n) + ": " + child_text + "\n";
        if (child_fid_norm >= opts.epsilon) {
            std::vector<Anchor> anchors;
            collect_anchors(tree, child_id, d_emb, opts, anchors);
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
        }
        ++n;
    }
    content += "Budget: children total \u2248 " + std::to_string(m_sent) +
               " tokens; your summary must be \u2264 " + std::to_string(output_budget) +
               " tokens.\n";
    return content;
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

// The (E4) correction line appended to the user message on the ONE re-prompt: the
// previous draft measured X tokens against the sent children total M_sent.
std::string build_correction_line(std::size_t draft_tokens, std::size_t m) {
    return "Your previous response was " + std::to_string(draft_tokens) + " tokens; the limit is " +
           std::to_string(m) + ". Rewrite the summary so it is at most " + std::to_string(m) +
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

// Whitespace predicate shared with hard_truncate (same unsigned-char cast as
// hard_truncate: std::isspace must never see a negative char).
bool is_space_like(const char c) {
    return std::isspace(static_cast<unsigned char>(c)) != 0;
}

// All-whitespace or empty: a response that carries no draft text. content is
// the ONLY summary source — the client's reasoning_content capture is never
// consulted here (thinking is not a draft).
bool is_blank(const std::string &s) {
    return std::all_of(s.begin(), s.end(), is_space_like);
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
    if (opts.alpha <= 0.0F || opts.alpha >= 1.0F) {
        throw std::invalid_argument("summarize_subtree: opts.alpha must lie strictly in (0, 1)");
    }
    if (opts.epsilon < 0.0F) {
        throw std::invalid_argument("summarize_subtree: opts.epsilon must be >= 0");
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
        (void)fidelity_norm(child, d_emb);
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
        // truncated to fit (context_window - overhead).
        const std::size_t overhead =
            setr::core::estimate_tokens(build_system_prompt(m_raw)) + kContextFramingOverheadTokens;
        const std::size_t children_budget =
            (context_window > overhead) ? (context_window - overhead) : 0;
        if (m_raw > children_budget) {
            std::size_t remaining = children_budget;
            for (const NodeId child_id : p.child_ids) {
                const std::string &text = tree.node(child_id).text;
                if (remaining == 0) {
                    truncated_child_texts.push_back(std::string());  // omitted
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

    // (C1-cap) Soft OUTPUT budget (future-work item 12): opts.summary_token_cap
    // is an ASK, not an input truncation. Children are sent full (or truncated
    // only by the context window, ADR-0017 §8) and the budget line's context
    // clause keeps the SENT children total M_sent while its REQUIREMENT clause
    // states the EFFECTIVE output budget (see build_user_content). The cap is
    // SOFT-ONLY: it shapes system rule 5 and the budget line's requirement
    // clause, but the (E4) enforcement — the draft-vs-M_sent comparison, the
    // correction line, and the hard-truncate floor 4·M_sent + 3 — keys to the
    // sent children total M_sent, never to the cap, so the cap can never fire a
    // re-prompt or a truncation. When engaged (cap > 0) and smaller than M_sent,
    // the cap replaces M_sent as the output budget the model is ASKED for. With
    // cap = 0 or cap ≥ M_sent the output budget IS M_sent: byte-identical to the
    // uncapped behavior.
    const std::size_t output_budget = opts.summary_token_cap > 0 && opts.summary_token_cap < m_sent
                                          ? opts.summary_token_cap
                                          : m_sent;

    // Context assembly (C1) — children summaries + ε-gated anchors ONLY. The anchor
    // walks validate every descendant they touch; all of this happens before any
    // LLM call, so a malformed tree throws with the tree unmutated.
    const std::string user_content =
        build_user_content(tree, P, d_emb, opts, m_sent, output_budget,
                           truncated_child_texts.empty() ? nullptr : &truncated_child_texts);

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
                       ChatMessage{"user", user_content}};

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
        const std::string first_draft = draft.text;
        params.messages[1].content =
            user_content + "\n\n" +
            build_correction_line(setr::core::estimate_tokens(draft.text), m_sent);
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
    if (draft.embedding.size() != d_emb) {
        throw std::logic_error("summarize_subtree: embedder returned " +
                               std::to_string(draft.embedding.size()) +
                               " floats but dim()=" + std::to_string(d_emb));
    }

    // (S1/S2-b) Post-success mutation — only after a fully successful final draft.
    Node &p = tree.node(P);
    p.text = std::move(draft.text);
    p.own_embedding = Embedding{std::move(draft.embedding)};

    // (PD1) Propagate via the canonical DP recompute over the requested scope:
    // the whole tree (compute_fidelity_loss) or P's subtree
    // (compute_subtree_fidelity_loss) — one tested copy of the ADR-0003 §3-§4
    // recurrence either way.
    if (scope == SummarizeDpScope::WholeTree) {
        setr::core::compute_fidelity_loss(tree, d_emb);
    } else {
        setr::core::compute_subtree_fidelity_loss(tree, P, d_emb);
    }
}

}  // namespace setr::maintain
