#include "tree_rag/maintain/maintain_subtree.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tree_rag/core/embedding.hpp"
#include "tree_rag/core/fidelity.hpp"
#include "tree_rag/maintain/clustering.hpp"
#include "tree_rag/maintain/summarize_subtree.hpp"

namespace tree_rag::maintain {

namespace {

using tree_rag::core::Calibration;
using tree_rag::core::Embedding;
using tree_rag::core::Node;
using tree_rag::core::NodeId;
using tree_rag::core::Tree;

[[noreturn]] void malformed(const std::string& message) {
    throw std::logic_error(message);
}

// The RC4 gate's deterministic median: sort ascending and take the middle element;
// for an even count take the LOWER of the two middles (index (n-1)/2), so the
// result depends only on the multiset, never on the input order. An empty set has
// no median — the callers all gate on P having ≥ 1 child first.
float median(std::vector<float> values) {
    if (values.empty()) {
        malformed("maintain_subtree: median of an empty set");
    }
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) / 2];
}

// The L2 norm of a node's stored fidelity, demanding the ambient dimension so an
// empty/uncomputed fidelity is caught instead of silently treated as zero —
// mirrors insert_leaf/summarize_subtree's fidelity-norm check (design (B)).
float fidelity_norm(const Node& node, std::size_t d_emb, const char* context) {
    if (node.fidelity.size() != d_emb) {
        malformed(std::string(context) + " node id=" + std::to_string(node.id) +
                  " has no computed fidelity of dimension d_emb=" +
                  std::to_string(d_emb) + " (got " +
                  std::to_string(node.fidelity.size()) + ")");
    }
    float norm_sq = 0.0F;
    for (const float v : node.fidelity) {
        norm_sq += v * v;
    }
    return std::sqrt(norm_sq);
}

// Component-wise mean of the members' own_embeddings — the birth embedding of a
// regroup group node (its text is "" until summarized). Every member must carry a
// set own_embedding of exactly d_emb components (else std::logic_error); the
// members are pre-existing nodes, so a mismatch is a corrupt arena, not a caller
// bug.
Embedding mean_embedding(const Tree& tree, const std::vector<NodeId>& members,
                         std::size_t d_emb) {
    std::vector<float> sum(d_emb, 0.0F);
    for (const NodeId member : members) {
        const Node& m = tree.node(member);
        if (m.own_embedding.values.size() != d_emb) {
            malformed("maintain_subtree: regroup member id=" +
                      std::to_string(member) + " own_embedding dimension " +
                      std::to_string(m.own_embedding.values.size()) +
                      " != d_emb=" + std::to_string(d_emb));
        }
        for (std::size_t k = 0; k < d_emb; ++k) {
            sum[k] += m.own_embedding.values[k];
        }
    }
    const float count = static_cast<float>(members.size());
    for (std::size_t k = 0; k < d_emb; ++k) {
        sum[k] /= count;
    }
    return Embedding{std::move(sum)};
}

// ---------------------------------------------------------------------------
// LLM-facilitated clustering of a small child set (|S| < k_min, ADR-0006 §3d)
// ---------------------------------------------------------------------------

// The clustering system prompt: the one constant of the maintainer's second tool
// call (ADR-0005 §4). Wording is internal — the contract is the line grammar
// `Group <n>: <id>; <id>; ...`, which parse_cluster_response enforces at the
// boundary. The "at most 7 children per group" bound below is the LLM-facing
// mirror of kDefaultArityCap (arity.hpp); it stays a LITERAL because it is prompt
// prose, not code — parse_cluster_response enforces the same bound with
// kDefaultArityCap at the boundary.
constexpr std::string_view kClusterSystemPrompt =
    "You are the tree-maintenance clustering assistant for a hierarchical "
    "knowledge base. Group the given child nodes into coherent clusters by "
    "semantic similarity. Rules: assign every child to exactly one group; a group "
    "may contain a single child; at most 7 children per group; output ONLY lines "
    "of the form `Group <n>: <id>; <id>; ...` where <n> is a 1-based group number "
    "and <id> is a numeric child id from the input.";

// (C1) The clustering user message: one labeled line per child,
//   Child <n>: <id>: <text>
// — <n> the 1-based index, <id> the numeric arena id, <text> the child's stored
// text (a summary for an internal child, an atomic assertion for a leaf).
std::string build_cluster_user_content(const Tree& tree,
                                       const std::vector<NodeId>& members) {
    std::string content;
    std::size_t n = 1;
    for (const NodeId member : members) {
        content += "Child " + std::to_string(n) + ": " + std::to_string(member) +
                   ": " + tree.node(member).text + "\n";
        ++n;
    }
    return content;
}

// One parsed group line: a 1-based group number plus its member ids (as emitted,
// order not yet normalized).
struct ClusterLine {
    std::size_t group_number;
    std::vector<NodeId> members;
};

// Parses a single `Group <n>: <id>; <id>; ...` line (no leading/trailing
// whitespace). Returns false on any deviation: missing "Group " prefix, a
// non-positive or non-numeric group number, a missing ": " separator, a
// non-numeric id, or a trailing token (e.g. a stray "; " at the end).
bool parse_group_line(std::string_view line, ClusterLine& out) {
    constexpr std::string_view kGroupPrefix = "Group ";
    if (!line.starts_with(kGroupPrefix)) {
        return false;
    }
    line.remove_prefix(kGroupPrefix.size());

    std::size_t number = 0;
    std::size_t digits = 0;
    while (!line.empty() && line.front() >= '0' && line.front() <= '9') {
        number = number * 10 + static_cast<std::size_t>(line.front() - '0');
        line.remove_prefix(1);
        ++digits;
    }
    if (digits == 0 || number == 0) {
        return false;
    }
    if (!line.starts_with(": ")) {
        return false;
    }
    line.remove_prefix(2);

    std::vector<NodeId> members;
    while (!line.empty()) {
        std::size_t id = 0;
        std::size_t id_digits = 0;
        while (!line.empty() && line.front() >= '0' && line.front() <= '9') {
            id = id * 10 + static_cast<std::size_t>(line.front() - '0');
            line.remove_prefix(1);
            ++id_digits;
        }
        if (id_digits == 0) {
            return false;
        }
        members.push_back(static_cast<NodeId>(id));
        if (line.empty()) {
            break;
        }
        if (!line.starts_with("; ")) {
            return false;
        }
        line.remove_prefix(2);
    }
    if (members.empty()) {
        return false;
    }
    out = ClusterLine{number, std::move(members)};
    return true;
}

// Parses the full clustering response at the boundary into trusted groups. The
// parse enforces the complete contract:
//   * every non-blank line must be a valid `Group <n>: ...` line (blank lines are
//     tolerated — a trailing newline is not content);
//   * the group numbers must be exactly 1..G (each once);
//   * every member of the input set is assigned to exactly one group — no member
//     missing, no member repeated, no unknown id (completeness);
//   * no group may exceed 7 members.
// Returns false on any deviation (the caller retries once, then fails loud).
// On success the output is normalized for determinism: members within each group
// are sorted ascending and the groups are ordered by their lowest member id.
bool parse_cluster_response(std::string_view content,
                            const std::vector<NodeId>& members,
                            std::vector<std::vector<NodeId>>& groups) {
    std::vector<ClusterLine> lines;
    std::size_t pos = 0;
    while (pos < content.size()) {
        const std::size_t end = content.find('\n', pos);
        std::string_view line =
            content.substr(pos, end == std::string_view::npos ? content.size() - pos
                                                              : end - pos);
        pos = end == std::string_view::npos ? content.size() : end + 1;

        while (!line.empty() &&
               (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) {
            line.remove_prefix(1);
        }
        while (!line.empty() &&
               (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) {
            line.remove_suffix(1);
        }
        if (line.empty()) {
            continue;  // blank line: tolerated, not a group line
        }
        ClusterLine parsed;
        if (!parse_group_line(line, parsed)) {
            return false;  // an extra/malformed content line
        }
        lines.push_back(std::move(parsed));
    }
    if (lines.empty()) {
        return false;  // no groups at all: every member is missing
    }

    // Group numbers must be exactly 1..G, each once.
    std::vector<std::size_t> numbers;
    numbers.reserve(lines.size());
    for (const ClusterLine& l : lines) {
        numbers.push_back(l.group_number);
    }
    std::sort(numbers.begin(), numbers.end());
    for (std::size_t i = 0; i < numbers.size(); ++i) {
        if (numbers[i] != i + 1) {
            return false;
        }
    }

    // Completeness: each member assigned exactly once; no repeats; no unknown ids.
    std::unordered_map<NodeId, std::size_t> assigned;
    for (const NodeId member : members) {
        assigned.emplace(member, 0);
    }
    for (const ClusterLine& l : lines) {
        if (l.members.size() > kDefaultArityCap) {
            return false;
        }
        for (const NodeId id : l.members) {
            const auto it = assigned.find(id);
            if (it == assigned.end()) {
                return false;  // unknown id
            }
            if (it->second != 0) {
                return false;  // repeated id
            }
            it->second = 1;
        }
    }
    for (const auto& entry : assigned) {
        if (entry.second != 1) {
            return false;  // missing member
        }
    }

    // Deterministic normalization: members ascending within a group; groups
    // ordered by their lowest member id (groups are disjoint, so the lowest member
    // id is unique per group).
    groups.clear();
    groups.reserve(lines.size());
    for (const ClusterLine& l : lines) {
        std::vector<NodeId> group_members = l.members;
        std::sort(group_members.begin(), group_members.end());
        groups.push_back(std::move(group_members));
    }
    std::sort(groups.begin(), groups.end(),
              [](const std::vector<NodeId>& a, const std::vector<NodeId>& b) {
                  return a.front() < b.front();
              });
    return true;
}

// A single-line, bounded preview of an LLM response for error messages: newlines
// collapse to spaces, length capped at 200 chars.
std::string excerpt(std::string_view content) {
    constexpr std::size_t kExcerptChars = 200;
    std::string result;
    result.reserve(kExcerptChars);
    for (const char c : content) {
        if (result.size() == kExcerptChars) {
            break;
        }
        result.push_back(c == '\n' || c == '\r' ? ' ' : c);
    }
    return result;
}

// Clusters `members` via the Target LLM (temperature 0, max_tokens 512): ONE
// initial call, ONE retry on a malformed/incomplete response — never more than 2
// LLM calls total — then throws std::runtime_error with a bounded excerpt of the
// final response. On success returns the deterministic group partition (each group
// ≥ 1 member; members ascending; groups ordered by lowest member id).
std::vector<std::vector<NodeId>> cluster_children_llm(
    const Tree& tree, const TargetLLM& llm, const std::vector<NodeId>& members) {
    if (members.empty()) {
        malformed("maintain_subtree: cluster_children_llm requires at least one member");
    }

    ChatParams params;
    params.temperature = 0.0F;
    params.max_tokens = 512;
    params.messages = {ChatMessage{"system", std::string(kClusterSystemPrompt)},
                       ChatMessage{"user", build_cluster_user_content(tree, members)}};

    std::string last_content;
    std::vector<std::vector<NodeId>> groups;
    for (std::size_t attempt = 0; attempt < 2; ++attempt) {
        last_content = llm.complete(params).content;
        if (parse_cluster_response(last_content, members, groups)) {
            return groups;
        }
    }
    throw std::runtime_error("maintain_subtree: LLM clustering output malformed after "
                             "retry; excerpt: \"" +
                             excerpt(last_content) + "\"");
}

// The next arena id (the id add_node will assign): the arena ids are the dense
// indices 0..N-1, so probe for the first out-of-range id. Mirrors insert_leaf.
std::size_t next_free_id(const Tree& tree) {
    std::size_t id = 0;
    try {
        while (true) {
            (void)tree.node(static_cast<NodeId>(id));
            ++id;
        }
    } catch (const std::out_of_range&) {
        return id;
    }
}

// ---------------------------------------------------------------------------
// Deterministic (Leiden-based) child-set clustering — the arity-repair workhorse
// ---------------------------------------------------------------------------

// Cosine between two groups' mean embeddings, clamped to [0, 1]: a negative or
// NaN similarity (the zero-mean case) ranks as 0 — mirroring knn_graph's
// negative-sim clamping — so the merge-loop max-selection never sees an
// unordered value and stays deterministic.
float group_cosine(const Tree& tree, const std::vector<NodeId>& a,
                   const std::vector<NodeId>& b, std::size_t d_emb) {
    const float s = tree_rag::core::cosine_similarity(mean_embedding(tree, a, d_emb),
                                                      mean_embedding(tree, b, d_emb));
    return s > 0.0F ? s : 0.0F;
}

// Deterministic ordering key of an UNORDERED group pair for tie-breaks: the
// pair with the lower lowest member id ranks first, then the lower
// second-lowest member id. Groups are disjoint, so each group's front id is
// unique and the key resolves every tie.
bool pair_ranks_before(std::size_t i, std::size_t j, std::size_t k, std::size_t l,
                       const std::vector<std::vector<NodeId>>& groups) {
    const NodeId a_low = std::min(groups[i].front(), groups[j].front());
    const NodeId a_high = std::max(groups[i].front(), groups[j].front());
    const NodeId b_low = std::min(groups[k].front(), groups[l].front());
    const NodeId b_high = std::max(groups[k].front(), groups[l].front());
    return a_low < b_low || (a_low == b_low && a_high < b_high);
}

// One pass of the merge loop: while more than `arity_cap` groups remain, merge
// the pair (combined member count ≤ arity_cap) with the MAXIMUM cosine between
// the two groups' mean embeddings; ties → the pair with the lower lowest member
// id, then the lower second-lowest member id (fully deterministic). The merged
// group's mean is recomputed by the next round's group_cosine calls.
//
// ONLY pairs whose combined size fits under the cap are ever merged — a merge
// can never create an over-cap group. When no such pair exists (e.g. eight
// groups of four under cap 7: every pair sums to 8 > 7) the loop simply EXITS —
// the count may still exceed the cap, and the caller's sequential repack is the
// terminal fallback. There is deliberately NO forced over-cap merge: an
// over-cap group would only oscillate with the split pass (merge [4,4] → 8 →
// split → [4,4] → ...) on deterministic re-runs.
void merge_groups_under_cap(const Tree& tree, std::vector<std::vector<NodeId>>& groups,
                            std::size_t d_emb, std::size_t arity_cap) {
    while (groups.size() > arity_cap) {
        bool found = false;
        std::size_t best_i = 0;
        std::size_t best_j = 0;
        float best_cosine = 0.0F;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            for (std::size_t j = i + 1; j < groups.size(); ++j) {
                if (groups[i].size() + groups[j].size() > arity_cap) {
                    continue;  // not mergable — the merged group would breach the cap
                }
                const float cosine = group_cosine(tree, groups[i], groups[j], d_emb);
                if (!found || cosine > best_cosine ||
                    (cosine == best_cosine &&
                     pair_ranks_before(i, j, best_i, best_j, groups))) {
                    found = true;
                    best_i = i;
                    best_j = j;
                    best_cosine = cosine;
                }
            }
        }
        if (!found) {
            return;  // no mergable pair: stop merging (the count stays > cap)
        }

        std::vector<NodeId> merged = groups[best_i];
        merged.insert(merged.end(), groups[best_j].begin(), groups[best_j].end());
        std::sort(merged.begin(), merged.end());
        groups[best_i] = std::move(merged);
        groups.erase(groups.begin() + static_cast<std::ptrdiff_t>(best_j));
    }
}

// Deterministic, LLM-free clustering of a child set into at most `arity_cap`
// groups of at most `arity_cap` members each (ADR-0004 §2b; slice 4f). The LLM
// clustering path (cluster_children_llm) cannot bound the group COUNT — its
// prompt/parse only cap group size — so the arity-repair paths (step 2, step 3
// |S| ≥ k_min) use THIS helper, which bounds BOTH ends of every group:
//
//   1. Leiden over the exact-kNN graph with k = member_count − 1 (the complete
//      graph on positive-sim pairs — the same first step as enforce_arity_cap)
//      at `resolution`; groups are the communities, members ascending within a
//      group, groups ordered by their lowest member id (the parse_cluster_response
//      normalization convention).
//   2. Merge loop (merge_groups_under_cap): while more than `arity_cap` groups
//      remain, merge the mergable pair (combined ≤ arity_cap) with the MAXIMUM
//      cosine between the group means; ties → lower lowest member id, then lower
//      second-lowest; the merged mean is recomputed after each merge. Merges
//      never create an over-cap group; when no mergable pair exists the loop
//      STOPS with the count possibly still above the cap (no forced merge).
//   3. Oversized split: every group larger than `arity_cap` is re-clustered as a
//      single community (partition all zeros) via enforce_arity_cap with the
//      same cap and resolution, and replaced by its pieces; then the merge loop
//      runs once more (at most one split→merge cycle).
//   4. Sequential repack (TERMINAL fallback): if the group count is STILL above
//      `arity_cap`, flatten all members in (current group id, member id) order
//      and refill fresh bins of capacity `arity_cap` sequentially (bin 0 first,
//      then bin 1, ...). The repack runs AT MOST ONCE — nothing after it can
//      raise the count again — so it is trivially terminating, and every step is
//      fixed-order deterministic.
//
// Result invariant: at most `arity_cap` groups, every group 1..arity_cap members
// — whenever the member count m ≤ arity_cap² (ceil(m / arity_cap) ≤ arity_cap).
// For m > arity_cap² the count bound is mathematically INFEASIBLE; the helper
// then returns its best effort (the repack's ceil(m / arity_cap) bins, each
// ≤ arity_cap members) and the CALLERS' infeasible-packing guard defers
// (degenerate-tree territory, cf. ADR-0014 degenerate root).
//
// Guards (fail fast, before any clustering): `members` must be non-empty, every
// member must carry a set own_embedding of exactly d_emb components (both
// malformed — the cluster_children_llm/mean_embedding mirrors), and
// arity_cap >= 1 / resolution > 0 (invalid_argument — the build_tree contract).
std::vector<std::vector<NodeId>> cluster_children_into_groups(
    const Tree& tree, const std::vector<NodeId>& members, std::size_t d_emb,
    std::size_t arity_cap, float resolution) {
    if (members.empty()) {
        malformed("maintain_subtree: cluster_children_into_groups requires at least "
                  "one member");
    }
    if (arity_cap < 1) {
        throw std::invalid_argument("maintain_subtree: cluster_children_into_groups "
                                    "arity_cap must be >= 1");
    }
    if (!(resolution > 0.0F)) {
        throw std::invalid_argument("maintain_subtree: cluster_children_into_groups "
                                    "resolution must be > 0");
    }
    std::vector<Embedding> embs;
    embs.reserve(members.size());
    for (const NodeId member : members) {
        const Node& m = tree.node(member);
        if (m.own_embedding.values.size() != d_emb) {
            malformed("maintain_subtree: regroup member id=" + std::to_string(member) +
                      " own_embedding dimension " +
                      std::to_string(m.own_embedding.values.size()) +
                      " != d_emb=" + std::to_string(d_emb));
        }
        embs.push_back(m.own_embedding);
    }

    // 1. Leiden over the complete graph on positive-sim pairs (k = n − 1).
    const std::vector<std::size_t> part =
        leiden_communities(knn_graph(embs, members.size() - 1), resolution);

    std::vector<std::vector<NodeId>> groups;
    for (std::size_t i = 0; i < members.size(); ++i) {
        const std::size_t community = part[i];
        while (groups.size() <= community) {
            groups.emplace_back();
        }
        groups[community].push_back(members[i]);
    }
    std::sort(groups.begin(), groups.end(),
              [](const std::vector<NodeId>& a, const std::vector<NodeId>& b) {
                  return a.front() < b.front();
              });

    // 2. Merge loop.
    merge_groups_under_cap(tree, groups, d_emb, arity_cap);

    // 3. Oversized split: every group above the cap is re-clustered as one
    // community and replaced by its pieces.
    std::vector<std::vector<NodeId>> after_split;
    after_split.reserve(groups.size());
    for (const std::vector<NodeId>& group : groups) {
        if (group.size() <= arity_cap) {
            after_split.push_back(group);
            continue;
        }
        std::vector<Embedding> group_embs;
        group_embs.reserve(group.size());
        for (const NodeId member : group) {
            group_embs.push_back(tree.node(member).own_embedding);
        }
        const std::vector<std::size_t> pieces = enforce_arity_cap(
            std::vector<std::size_t>(group.size(), 0), group_embs, arity_cap,
            resolution);
        std::vector<std::vector<NodeId>> piece_groups;
        for (std::size_t i = 0; i < group.size(); ++i) {
            const std::size_t piece = pieces[i];
            while (piece_groups.size() <= piece) {
                piece_groups.emplace_back();
            }
            piece_groups[piece].push_back(group[i]);
        }
        std::sort(piece_groups.begin(), piece_groups.end(),
                  [](const std::vector<NodeId>& a, const std::vector<NodeId>& b) {
                      return a.front() < b.front();
                  });
        after_split.insert(after_split.end(), piece_groups.begin(), piece_groups.end());
    }
    std::sort(after_split.begin(), after_split.end(),
              [](const std::vector<NodeId>& a, const std::vector<NodeId>& b) {
                  return a.front() < b.front();
              });
    groups = std::move(after_split);

    // 4. Re-run the merge loop once (at most one split→merge cycle; after the
    // split pass every group fits under the cap, so the loop can only reduce
    // the count further — it cannot create an over-cap group).
    merge_groups_under_cap(tree, groups, d_emb, arity_cap);

    // 5. Sequential repack — TERMINAL fallback, reachable only when the count
    // is still above the cap after merge+split (the merge loop exited with no
    // mergable pair). Flatten all members in (current group id, member id)
    // order and refill fresh bins of capacity `arity_cap` sequentially: bin 0
    // first, then bin 1, ... . Every bin except possibly the last holds exactly
    // `arity_cap` members, so the result has ceil(m / arity_cap) groups — at
    // most `arity_cap` of them whenever m ≤ arity_cap². Runs at most once and
    // terminates trivially.
    if (groups.size() > arity_cap) {
        std::vector<NodeId> flat;
        flat.reserve(members.size());
        for (const std::vector<NodeId>& group : groups) {
            flat.insert(flat.end(), group.begin(), group.end());
        }
        groups.clear();
        for (std::size_t start = 0; start < flat.size(); start += arity_cap) {
            const std::size_t end = std::min(start + arity_cap, flat.size());
            std::vector<NodeId> bin(flat.begin() + static_cast<std::ptrdiff_t>(start),
                                    flat.begin() + static_cast<std::ptrdiff_t>(end));
            std::sort(bin.begin(), bin.end());  // members ascending (the helper convention)
            groups.push_back(std::move(bin));
        }
        // Groups ordered by their lowest member id (the helper convention).
        std::sort(groups.begin(), groups.end(),
                  [](const std::vector<NodeId>& a, const std::vector<NodeId>& b) {
                      return a.front() < b.front();
                  });
    }

    return groups;
}

// ---------------------------------------------------------------------------
// maintenance_sweep recursion
// ---------------------------------------------------------------------------

void sweep_from(Tree& tree, const tree_rag::core::Embedder& embedder,
                const TargetLLM& llm, const MaintainOptions& opts,
                const Calibration& cal, NodeId P,
                std::unordered_set<NodeId>& flagged) {
    const Node& p = tree.node(P);
    if (p.is_leaf) {
        return;  // leaves are never maintained
    }

    // Post-order: snapshot children BEFORE recursing — a child's regroup appends
    // new children to P; they are freshly summarized and skipped this pass.
    const std::vector<NodeId> children = tree.children(P);
    for (const NodeId child : children) {
        sweep_from(tree, embedder, llm, opts, cal, child, flagged);
    }

    // Process P iff the gate fires OR a flagged child must not be skipped because
    // its parent fails the gate.
    const Node& p_now = tree.node(P);
    bool has_flagged_child = false;
    for (const NodeId child : children) {
        if (flagged.contains(child)) {
            has_flagged_child = true;
            break;
        }
    }
    if (!needs_maintenance(p_now, cal, opts) && !has_flagged_child) {
        return;
    }

    const MaintainResult result =
        maintain_subtree(tree, embedder, llm, opts, P, flagged);
    if (result.restructure_needed) {
        flagged.insert(P);
    }
}

}  // namespace

bool needs_maintenance(const Node& node, const Calibration& cal,
                       const MaintainOptions& opts) {
    // The RC4 gate (ADR-0006 §3): either metric leg breaching its calibrated
    // baseline, OR the structural arity leg: an internal node holding more than
    // opts.arity_cap children (ADR-0004 §2b) is ALWAYS due — the sweep must visit
    // it so maintain_subtree step 2 can repair it. A node with an empty fidelity
    // (a leaf, or a node the DP has not touched) contributes norm 0 — never gated
    // by the fidelity leg. Leaves have empty child_ids (0 > arity_cap is false
    // for any arity_cap >= 1), so the arity leg is inert for them.
    float fidelity_norm_sq = 0.0F;
    for (const float v : node.fidelity) {
        fidelity_norm_sq += v * v;
    }
    return node.loss > opts.lambda_loss * cal.loss_baseline ||
           std::sqrt(fidelity_norm_sq) > opts.lambda_fid * cal.fidelity_baseline ||
           node.child_ids.size() > opts.arity_cap;
}

MaintainResult maintain_subtree(Tree& tree, const tree_rag::core::Embedder& embedder,
                                const TargetLLM& llm, const MaintainOptions& opts,
                                NodeId P,
                                const std::unordered_set<NodeId>& flagged_children) {
    // Guard clauses, before any LLM call or tree mutation. P must exist:
    // Tree::node(P) throws std::out_of_range (a std::logic_error subclass) for a
    // nonexistent id — propagated as-is (documented in the header).
    const Node& p = tree.node(P);
    if (p.is_leaf) {
        malformed("maintain_subtree: P id=" + std::to_string(P) +
                  " is a leaf; only internal nodes carry maintenance");
    }
    if (p.child_ids.empty()) {
        malformed("maintain_subtree: P id=" + std::to_string(P) +
                  " has no children; nothing to maintain");
    }
    const std::size_t d_emb = embedder.dim();
    if (d_emb == 0) {
        throw std::logic_error("maintain_subtree: embedder.dim() must be positive");
    }
    const SummarizeOptions summarize_opts{.epsilon = opts.epsilon,
                                          .k_anchor = opts.k_anchor,
                                          .alpha = opts.alpha};

    // -----------------------------------------------------------------------
    // Step 1 — depth anomaly → flatten (ADR-0005 §4.1, ADR-0006 §3). A child
    // whose subtree is anomalously deep for its siblings is promoted one level:
    // its own deepest grandchild moves up to P, then both affected summaries are
    // rewritten bottom-up. When no flattenable breacher exists the machine falls
    // through to step 2.
    // -----------------------------------------------------------------------
    const std::vector<NodeId> children = tree.children(P);
    {
        std::vector<float> depths;
        depths.reserve(children.size());
        for (const NodeId child : children) {
            depths.push_back(static_cast<float>(tree.node(child).subtree_depth));
        }
        const float depth_median = median(std::move(depths));

        // The breaching child with the MAXIMUM subtree_depth (tie → lowest id).
        bool breaching = false;
        NodeId breacher = 0;
        std::uint32_t breacher_depth = 0;
        for (const NodeId child : children) {
            const Node& c = tree.node(child);
            if (static_cast<float>(c.subtree_depth) <=
                depth_median + static_cast<float>(opts.delta)) {
                continue;  // not breaching
            }
            if (!breaching || c.subtree_depth > breacher_depth ||
                (c.subtree_depth == breacher_depth && child < breacher)) {
                breacher = child;
                breacher_depth = c.subtree_depth;
                breaching = true;
            }
        }
        if (breaching) {
            const Node& breacher_node = tree.node(breacher);
            // Promote only when the flatten is possible AND P has room under the
            // branching-factor cap (ADR-0004 §2b): appending G* to an
            // at-cap P would breach it. A promotion barred by the cap falls
            // through to step 2, which repairs P if it is actually over.
            if (breacher_node.child_ids.size() >= 2 &&
                tree.node(P).child_ids.size() < opts.arity_cap) {
                // G* = C_k's child with the maximum subtree_depth (tie → lowest id).
                NodeId gstar = breacher_node.child_ids.front();
                std::uint32_t gstar_depth = tree.node(gstar).subtree_depth;
                for (const NodeId grandchild : breacher_node.child_ids) {
                    const std::uint32_t depth = tree.node(grandchild).subtree_depth;
                    if (depth > gstar_depth ||
                        (depth == gstar_depth && grandchild < gstar)) {
                        gstar = grandchild;
                        gstar_depth = depth;
                    }
                }

                // Promote G*: remove it from C_k's children (remaining children
                // keep their order) and append it to P's children.
                std::vector<NodeId>& ck_children = tree.node(breacher).child_ids;
                ck_children.erase(
                    std::remove(ck_children.begin(), ck_children.end(), gstar),
                    ck_children.end());
                tree.node(P).child_ids.push_back(gstar);

                // Re-summarize bottom-up: C_k, then P (each call recomputes the
                // whole-tree DP); then refresh the depths the promotion
                // invalidated.
                (void)summarize_subtree(tree, embedder, llm, summarize_opts, breacher);
                (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
                tree_rag::core::compute_subtree_depths(tree);
                return MaintainResult{.flattened = true};
            }
            // Flatten impossible or barred: C_k has fewer than 2 children —
            // promoting its only child would strand it as a childless internal
            // (the arena has no node deletion) — or P is at the arity cap.
            // Fall through to step 2 (which repairs P if it is actually over).
        }
    }

    // -----------------------------------------------------------------------
    // Step 2 — arity anomaly → deterministic Leiden-based regroup (slice 4f
    // intent landed for maintenance; ADR-0004 §2b). A parent holding more than
    // opts.arity_cap children is re-partitioned by cluster_children_into_groups,
    // which bounds BOTH the group count and every group's size by arity_cap —
    // the LLM clustering path cannot bound the count, so this path NEVER defers.
    // -----------------------------------------------------------------------
    if (children.size() > opts.arity_cap) {
        const std::vector<std::vector<NodeId>> groups = cluster_children_into_groups(
            tree, children, d_emb, opts.arity_cap, opts.resolution);

        // Infeasible-packing guard: the helper cannot bound the group count when
        // m > arity_cap² children — degenerate-tree territory, cf. ADR-0014
        // degenerate root. Defer with the tree untouched; the next pass retries.
        if (groups.size() > opts.arity_cap) {
            return MaintainResult{.deferred = true};
        }

        // No-change short-circuits (mirror step 3's): all singletons, or exactly
        // one group holding all members with size ≤ cap — re-materializing would
        // reproduce P. (With the helper's count bound these are vacuous here —
        // a > cap child set cannot collapse into ≤ cap singletons nor into one
        // ≤ cap group — but the parity guard keeps the two paths' contracts
        // identical.)
        const bool all_singletons =
            std::all_of(groups.begin(), groups.end(),
                        [](const std::vector<NodeId>& g) { return g.size() == 1; });
        const bool one_group_holds_all =
            groups.size() == 1 && groups.front().size() == children.size();
        if (all_singletons || one_group_holds_all) {
            return MaintainResult{};
        }

        // Materialize UNIFORMLY under P: singleton members stay direct children
        // of P; every ≥2-member group becomes a NEW group node (text "" — no LLM
        // here; birth embedding = members' mean; child_ids = the members)
        // appended to P. P's arity becomes the group count ≤ arity_cap by
        // construction.
        std::vector<NodeId> reparented;
        reparented.reserve(groups.size());
        std::vector<NodeId> new_group_nodes;  // creation order
        for (const std::vector<NodeId>& group : groups) {
            if (group.size() == 1) {
                reparented.push_back(group.front());
                continue;
            }
            Node group_node;
            group_node.text = "";
            group_node.is_leaf = false;
            group_node.own_embedding = mean_embedding(tree, group, d_emb);
            group_node.child_ids = group;
            const NodeId new_id = static_cast<NodeId>(next_free_id(tree));
            tree.add_node(std::move(group_node));
            new_group_nodes.push_back(new_id);
            reparented.push_back(new_id);
        }
        tree.node(P).child_ids = std::move(reparented);

        // Summarize bottom-up: each new group node (creation order), then P;
        // then refresh the depths the regroup invalidated.
        for (const NodeId new_node : new_group_nodes) {
            (void)summarize_subtree(tree, embedder, llm, summarize_opts, new_node);
        }
        (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
        tree_rag::core::compute_subtree_depths(tree);
        return MaintainResult{.regrouped = true};
    }

    // -----------------------------------------------------------------------
    // Step 3 — RC3 loss anomaly / flagged child → regroup that child's children
    // (ADR-0005 §4.1, ADR-0006 §3a). The candidate is the child of P with the
    // LOWEST NodeId that is flagged or whose loss exceeds 3 × the median loss of
    // P's children. When no candidate exists the machine falls through to step 4.
    // -----------------------------------------------------------------------
    {
        std::vector<float> losses;
        losses.reserve(children.size());
        for (const NodeId child : children) {
            losses.push_back(tree.node(child).loss);
        }
        const float anomaly_threshold = 3.0F * median(std::move(losses));

        bool found = false;
        NodeId candidate = 0;
        for (const NodeId child : children) {
            const Node& c = tree.node(child);
            if (!flagged_children.contains(child) && c.loss <= anomaly_threshold) {
                continue;  // not flagged, not anomalous
            }
            if (!found || child < candidate) {
                candidate = child;
                found = true;
            }
        }
        if (found) {
            // A leaf can never breach the loss gate (its loss is 0) and has no
            // children to regroup — a flagged leaf is a malformed trigger.
            const Node& ck = tree.node(candidate);
            if (ck.is_leaf) {
                malformed("maintain_subtree: regroup target C_k id=" +
                          std::to_string(candidate) +
                          " is a leaf; a flagged/anomalous child must be internal");
            }
            const std::vector<NodeId> s = tree.children(candidate);
            if (s.empty()) {
                malformed("maintain_subtree: regroup target C_k id=" +
                          std::to_string(candidate) +
                          " has no children; a childless internal is malformed");
            }

            // |S| ≥ k_min routes to the deterministic Leiden regroup (slice 4f
            // intent landed for maintenance): cluster_children_into_groups bounds
            // BOTH the group count and every group's size by arity_cap. The
            // LLM-facilitated clustering (existing path below) stays for
            // |S| < k_min per ADR-0006 §3d.
            if (s.size() >= 5) {
                const std::vector<std::vector<NodeId>> groups =
                    cluster_children_into_groups(tree, s, d_emb, opts.arity_cap,
                                                 opts.resolution);

                // Infeasible-packing guard: the helper cannot bound the group
                // count when m > arity_cap² members — degenerate-tree territory,
                // cf. ADR-0014 degenerate root. Defer with the tree untouched;
                // the next pass retries.
                if (groups.size() > opts.arity_cap) {
                    return MaintainResult{.deferred = true};
                }

                // No-change short-circuits (the step-3 parity contract): all
                // singletons, or exactly one group holding all of S with size ≤
                // cap — the cluster is already one coherent block (same as the
                // LLM path's one_group_holds_all).
                const bool all_singletons =
                    std::all_of(groups.begin(), groups.end(),
                                [](const std::vector<NodeId>& g) {
                                    return g.size() == 1;
                                });
                const bool one_group_holds_all =
                    groups.size() == 1 && groups.front().size() == s.size();
                if (all_singletons || one_group_holds_all) {
                    return MaintainResult{};
                }

                // Materialize UNIFORMLY under C_k (NOT the re-purpose shape):
                // C_k.child_ids becomes [singleton member ids + new group node
                // ids] in helper order — singleton members stay direct children
                // of C_k; every ≥2-member group becomes a new group node (text
                // "", birth embedding = members' mean) appended to C_k. C_k's
                // arity becomes the group count ≤ arity_cap by construction; P
                // is NOT touched — no P-insertion on this path (kills the
                // P-breach vector entirely).
                std::vector<NodeId> regrouped_ck;
                regrouped_ck.reserve(groups.size());
                std::vector<NodeId> new_group_nodes;  // creation order
                for (const std::vector<NodeId>& group : groups) {
                    if (group.size() == 1) {
                        regrouped_ck.push_back(group.front());
                        continue;
                    }
                    Node group_node;
                    group_node.text = "";
                    group_node.is_leaf = false;
                    group_node.own_embedding = mean_embedding(tree, group, d_emb);
                    group_node.child_ids = group;
                    const NodeId new_id = static_cast<NodeId>(next_free_id(tree));
                    tree.add_node(std::move(group_node));
                    new_group_nodes.push_back(new_id);
                    regrouped_ck.push_back(new_id);
                }
                tree.node(candidate).child_ids = std::move(regrouped_ck);

                // Summarize bottom-up: each new group node (creation order), then
                // C_k (P is untouched — its summary stays valid); then refresh
                // depths.
                for (const NodeId new_node : new_group_nodes) {
                    (void)summarize_subtree(tree, embedder, llm, summarize_opts,
                                            new_node);
                }
                (void)summarize_subtree(tree, embedder, llm, summarize_opts,
                                        candidate);
                tree_rag::core::compute_subtree_depths(tree);
                return MaintainResult{.regrouped = true};
            }

            // LLM-facilitated clustering (|S| < k_min, ADR-0006 §3d). A
            // malformed response after the helper's internal retry defers — the
            // tree is untouched.
            std::vector<std::vector<NodeId>> groups;
            try {
                groups = cluster_children_llm(tree, llm, s);
            } catch (const std::runtime_error&) {
                return MaintainResult{.deferred = true};
            }

            // No-change short-circuits: every group a singleton (nothing to
            // regroup) or exactly one group holding all of S (the cluster is
            // already one coherent block — re-materializing would reproduce C_k).
            const bool all_singletons =
                std::all_of(groups.begin(), groups.end(),
                            [](const std::vector<NodeId>& g) { return g.size() == 1; });
            const bool one_group_holds_all =
                groups.size() == 1 && groups.front().size() == s.size();
            if (all_singletons || one_group_holds_all) {
                return MaintainResult{};
            }

            // Materialize the regroup — no node deletion anywhere. Split the
            // groups into the FIRST non-singleton group (which re-purposes C_k)
            // and the remaining non-singleton groups (each becomes a new sibling
            // of C_k under P).
            const auto first_nonsingleton =
                std::find_if(groups.begin(), groups.end(),
                             [](const std::vector<NodeId>& g) { return g.size() >= 2; });
            if (first_nonsingleton == groups.end()) {
                malformed("maintain_subtree: regroup short-circuit violated — no "
                          "non-singleton group materialized");
            }

            // P-capacity gate (ADR-0004 §2b), BEFORE any mutation: the regroup
            // appends one new sibling of C_k under P per non-singleton group
            // beyond the FIRST (which re-purposes C_k itself). If that would
            // push P past opts.arity_cap, defer with the tree UNTOUCHED — the
            // regroup is not materialized; the next pass's step 2 repairs P's
            // arity first. The LLM path adds ≤ 1 new node for |S| < k_min, but
            // the gate is uniform and cheap.
            const std::size_t new_sibling_count = static_cast<std::size_t>(
                std::count_if(std::next(first_nonsingleton), groups.end(),
                              [](const std::vector<NodeId>& g) {
                                  return g.size() >= 2;
                              }));
            if (tree.node(P).child_ids.size() + new_sibling_count > opts.arity_cap) {
                return MaintainResult{.deferred = true};
            }

            std::vector<NodeId> new_group_nodes;  // in creation order
            for (auto it = std::next(first_nonsingleton); it != groups.end(); ++it) {
                if (it->size() < 2) {
                    continue;  // singleton members stay direct children of C_k
                }
                Node group_node;
                group_node.text = "";
                group_node.is_leaf = false;
                group_node.own_embedding = mean_embedding(tree, *it, d_emb);
                group_node.child_ids = *it;
                const NodeId new_id = static_cast<NodeId>(next_free_id(tree));
                tree.add_node(std::move(group_node));
                new_group_nodes.push_back(new_id);
            }

            // Re-purpose C_k: the FIRST non-singleton group's members, then the
            // singleton members in their original relative order (members of the
            // other non-singleton groups now live under their new group nodes).
            std::vector<NodeId> repurposed_ck = *first_nonsingleton;
            for (const NodeId member : s) {
                const bool singleton = std::any_of(
                    groups.begin(), groups.end(),
                    [member](const std::vector<NodeId>& g) {
                        return g.size() == 1 && g.front() == member;
                    });
                if (singleton) {
                    repurposed_ck.push_back(member);
                }
            }
            tree.node(candidate).child_ids = std::move(repurposed_ck);

            // The other non-singleton groups' new nodes join P as new siblings
            // of C_k.
            std::vector<NodeId>& p_children = tree.node(P).child_ids;
            p_children.insert(p_children.end(), new_group_nodes.begin(),
                              new_group_nodes.end());

            // Summarize bottom-up: each new group node (creation order), then
            // C_k, then P (each call recomputes the whole-tree DP); then refresh
            // depths.
            for (const NodeId new_node : new_group_nodes) {
                (void)summarize_subtree(tree, embedder, llm, summarize_opts, new_node);
            }
            (void)summarize_subtree(tree, embedder, llm, summarize_opts, candidate);
            (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
            tree_rag::core::compute_subtree_depths(tree);
            return MaintainResult{.regrouped = true};
        }
    }

    // -----------------------------------------------------------------------
    // Step 4 — RC2 re-summarize attempts (ADR-0005 §4.2, ADR-0006 §3b-§3c): N = 2
    // attempts to drive ||fidelity(P)|| below the local-sibling-median floor
    // 1.5 × median({ ||fidelity(C_i)|| : children of P }). Each attempt recomputes
    // the whole-tree DP, so P's fidelity is fresh at every check; a truncated
    // summary counts as a failed attempt (lossy by construction).
    // -----------------------------------------------------------------------
    std::vector<float> norms;
    norms.reserve(children.size());
    for (const NodeId child : children) {
        norms.push_back(
            fidelity_norm(tree.node(child), d_emb, "maintain_subtree: RC2 floor"));
    }
    const float floor = 1.5F * median(std::move(norms));

    const SummarizeResult first =
        summarize_subtree(tree, embedder, llm, summarize_opts, P);
    if (!first.truncated &&
        fidelity_norm(tree.node(P), d_emb, "maintain_subtree: RC2") < floor) {
        return MaintainResult{};
    }
    const SummarizeResult second =
        summarize_subtree(tree, embedder, llm, summarize_opts, P);
    if (!second.truncated &&
        fidelity_norm(tree.node(P), d_emb, "maintain_subtree: RC2") < floor) {
        return MaintainResult{};  // truncated stays false here by the guard
    }
    return MaintainResult{.truncated = second.truncated, .restructure_needed = true};
}

void maintenance_sweep(Tree& tree, const tree_rag::core::Embedder& embedder,
                       const TargetLLM& llm, const MaintainOptions& opts,
                       const Calibration& cal) {
    if (tree.empty()) {
        return;  // an empty arena has no root to walk
    }
    std::unordered_set<NodeId> flagged;
    sweep_from(tree, embedder, llm, opts, cal, tree.root(), flagged);
}

}  // namespace tree_rag::maintain
