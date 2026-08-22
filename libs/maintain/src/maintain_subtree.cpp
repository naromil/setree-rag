#include "setr/maintain/maintain_subtree.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/maintain/clustering.hpp"
#include "setr/maintain/summarize_subtree.hpp"

namespace setr::maintain {

namespace {

using setr::core::Calibration;
using setr::core::Embedding;
using setr::core::Node;
using setr::core::NodeId;
using setr::core::Tree;

[[noreturn]] void malformed(const std::string &message) {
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
float fidelity_norm(const Node &node, std::size_t d_emb, const char *context) {
    if (node.fidelity.size() != d_emb) {
        malformed(std::string(context) + " node id=" + std::to_string(node.id) +
                  " has no computed fidelity of dimension d_emb=" + std::to_string(d_emb) +
                  " (got " + std::to_string(node.fidelity.size()) + ")");
    }
    float norm_sq = 0.0F;
    for (const float v : node.fidelity) {
        norm_sq += v * v;
    }
    return std::sqrt(norm_sq);
}

// True when P is an internal node whose children are all leaves — the Layer
// Invariant's leaf-parent role (ADR-0018 §1). A leaf-parent has no internal
// children to flatten or regroup, so maintenance skips its structural steps.
bool is_leaf_parent(const Tree &tree, NodeId id) {
    const Node &node = tree.node(id);
    if (node.is_leaf || node.child_ids.empty()) {
        return false;
    }
    for (const NodeId child : node.child_ids) {
        if (!tree.node(child).is_leaf) {
            return false;
        }
    }
    return true;
}

// Component-wise mean of the members' own_embeddings — the birth embedding of a
// regroup group node (its text is "" until summarized). Every member must carry a
// set own_embedding of exactly d_emb components (else std::logic_error); the
// members are pre-existing nodes, so a mismatch is a corrupt arena, not a caller
// bug.
Embedding mean_embedding(const Tree &tree, const std::vector<NodeId> &members, std::size_t d_emb) {
    std::vector<float> sum(d_emb, 0.0F);
    for (const NodeId member : members) {
        const Node &m = tree.node(member);
        if (m.own_embedding.values.size() != d_emb) {
            malformed("maintain_subtree: regroup member id=" + std::to_string(member) +
                      " own_embedding dimension " + std::to_string(m.own_embedding.values.size()) +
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
// boundary. The "at most 7 children per group" bound below is prompt prose — a
// soft grouping preference for the LLM, kept as a LITERAL (it is not the removed
// tree-node arity cap, ADR-0017 §7); parse_cluster_response enforces the same
// bound with the literal 7 at the boundary. The "no more than 512 tokens" length
// ask is likewise prompt prose — a SOFT ask, never a wire max_tokens (ADR-0011
// amendment); the parse is the only strict gate on the response.
constexpr std::string_view kClusterSystemPrompt =
    "You are the tree-maintenance clustering assistant for a hierarchical "
    "knowledge base. Group the given child nodes into coherent clusters by "
    "semantic similarity. Rules: assign every child to exactly one group; a group "
    "may contain a single child; at most 7 children per group; output ONLY lines "
    "of the form `Group <n>: <id>; <id>; ...` where <n> is a 1-based group number "
    "and <id> is a numeric child id from the input; Length: the response must be "
    "no more than 512 tokens.";

// (C1) The clustering user message: one labeled line per child,
//   Child <n>: <id>: <text>
// — <n> the 1-based index, <id> the numeric arena id, <text> the child's stored
// text (a summary for an internal child, an atomic assertion for a leaf).
std::string build_cluster_user_content(const Tree &tree, const std::vector<NodeId> &members) {
    std::string content;
    std::size_t n = 1;
    for (const NodeId member : members) {
        content += "Child " + std::to_string(n) + ": " + std::to_string(member) + ": " +
                   tree.node(member).text + "\n";
        ++n;
    }
    return content;
}

// One parsed group line: a 1-based group number plus its member ids (as emitted,
// order not yet normalized).
struct ClusterLine {
    std::size_t group_number = 0;
    std::vector<NodeId> members;
};

// Parses a single `Group <n>: <id>; <id>; ...` line (no leading/trailing
// whitespace). Returns false on any deviation: missing "Group " prefix, a
// non-positive or non-numeric group number, a missing ": " separator, a
// non-numeric id, or a trailing token (e.g. a stray "; " at the end).
bool parse_group_line(std::string_view line, ClusterLine &out) {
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
bool parse_cluster_response(std::string_view content, const std::vector<NodeId> &members,
                            std::vector<std::vector<NodeId>> &groups) {
    std::vector<ClusterLine> lines;
    std::size_t pos = 0;
    while (pos < content.size()) {
        const std::size_t end = content.find('\n', pos);
        std::string_view line =
            content.substr(pos, end == std::string_view::npos ? content.size() - pos : end - pos);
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
    for (const ClusterLine &l : lines) {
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
    for (const ClusterLine &l : lines) {
        if (l.members.size() > 7) {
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
    for (const auto &entry : assigned) {
        if (entry.second != 1) {
            return false;  // missing member
        }
    }

    // Deterministic normalization: members ascending within a group; groups
    // ordered by their lowest member id (groups are disjoint, so the lowest member
    // id is unique per group).
    groups.clear();
    groups.reserve(lines.size());
    for (const ClusterLine &l : lines) {
        std::vector<NodeId> group_members = l.members;
        std::sort(group_members.begin(), group_members.end());
        groups.push_back(std::move(group_members));
    }
    std::sort(groups.begin(), groups.end(),
              [](const std::vector<NodeId> &a, const std::vector<NodeId> &b) {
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

// Clusters `members` via the Target LLM (temperature 0): ONE initial call, ONE
// retry on a malformed/incomplete response — never more than 2 LLM calls total —
// then throws std::runtime_error with a bounded excerpt of the final response.
// The ≤ 512-token length constraint is a SOFT ask in the system prompt, never a
// wire max_tokens (ADR-0011 amendment): the wire carries no hard cap and the
// parse below is the only strict gate. On success returns the deterministic
// group partition (each group ≥ 1 member; members ascending; groups ordered by
// lowest member id).
std::vector<std::vector<NodeId>> cluster_children_llm(const Tree &tree, const TargetLLM &llm,
                                                      const std::vector<NodeId> &members) {
    if (members.empty()) {
        malformed("maintain_subtree: cluster_children_llm requires at least one member");
    }

    ChatParams params;
    params.temperature = 0.0F;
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

// ---------------------------------------------------------------------------
// Deterministic (Leiden-based) child-set clustering — the step-2 regroup workhorse
// ---------------------------------------------------------------------------

// Deterministic, LLM-free clustering of a child set (ADR-0006 §3d): Leiden over
// the exact-kNN graph with k = member_count − 1 (the complete graph on
// positive-sim pairs) at `resolution`; groups are the communities, members
// ascending within a group, groups ordered by their lowest member id (the
// parse_cluster_response normalization convention). No arity bound: Leiden
// produces whatever it produces, and group nodes hold whatever Leiden assigns
// (ADR-0017 §7 — a wide node is not a budget hazard under the heap retrieval
// model).
//
// Guards (fail fast, before any clustering): `members` must be non-empty, every
// member must carry a set own_embedding of exactly d_emb components (both
// malformed — the cluster_children_llm/mean_embedding mirrors), and
// resolution > 0 (invalid_argument — the build_tree contract).
std::vector<std::vector<NodeId>> cluster_children_into_groups(const Tree &tree,
                                                              const std::vector<NodeId> &members,
                                                              std::size_t d_emb, float resolution) {
    if (members.empty()) {
        malformed("maintain_subtree: cluster_children_into_groups requires at least "
                  "one member");
    }
    if (!(resolution > 0.0F)) {
        throw std::invalid_argument("maintain_subtree: cluster_children_into_groups "
                                    "resolution must be > 0");
    }
    std::vector<Embedding> embs;
    embs.reserve(members.size());
    for (const NodeId member : members) {
        const Node &m = tree.node(member);
        if (m.own_embedding.values.size() != d_emb) {
            malformed("maintain_subtree: regroup member id=" + std::to_string(member) +
                      " own_embedding dimension " + std::to_string(m.own_embedding.values.size()) +
                      " != d_emb=" + std::to_string(d_emb));
        }
        embs.push_back(m.own_embedding);
    }

    // Leiden over the complete graph on positive-sim pairs (k = n − 1).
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
              [](const std::vector<NodeId> &a, const std::vector<NodeId> &b) {
                  return a.front() < b.front();
              });

    return groups;
}

// Steps 1-2 of maintain_subtree (Flatten + Regroup) for a NON-leaf-parent P.
// Returns a MaintainResult when a structural step fired (the caller returns it
// immediately) or std::nullopt when neither fired — the caller then falls
// through to Step 3 (RC2). Extracted so the leaf-parent guard in
// maintain_subtree is an early exit instead of wrapping both steps in nesting
// (Law 1). A pure leaf-parent never calls this (it has no internal children to
// flatten or regroup); a mixed parent does.
std::optional<MaintainResult>
flatten_and_regroup(Tree &tree, const setr::core::Embedder &embedder, const TargetLLM &llm,
                    const SummarizeOptions &summarize_opts, const MaintainOptions &opts, NodeId P,
                    const std::vector<NodeId> &children,
                    const std::unordered_set<NodeId> &flagged_children, std::size_t d_emb) {
    // -----------------------------------------------------------------------
    // Step 1 — depth anomaly → flatten (ADR-0005 §4.1, ADR-0006 §3). A child
    // whose subtree is anomalously deep for its siblings is promoted one level:
    // its own deepest grandchild moves up to P, then both affected summaries are
    // rewritten bottom-up. When no flattenable breacher exists the machine falls
    // through to step 2.
    // -----------------------------------------------------------------------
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
            const Node &c = tree.node(child);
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
            const Node &breacher_node = tree.node(breacher);
            // Promote only when the flatten is possible: C_k needs at least two
            // children (promoting its only child would strand it as a childless
            // internal — the arena has no node deletion). P ALWAYS accepts the
            // promoted grandchild — the arity cap was removed (ADR-0017 §7).
            if (breacher_node.child_ids.size() >= 2) {
                // G* = C_k's child with the maximum subtree_depth (tie → lowest id).
                NodeId gstar = breacher_node.child_ids.front();
                std::uint32_t gstar_depth = tree.node(gstar).subtree_depth;
                for (const NodeId grandchild : breacher_node.child_ids) {
                    const std::uint32_t depth = tree.node(grandchild).subtree_depth;
                    if (depth > gstar_depth || (depth == gstar_depth && grandchild < gstar)) {
                        gstar = grandchild;
                        gstar_depth = depth;
                    }
                }

                // Promote G*: remove it from C_k's children (remaining children
                // keep their order) and append it to P's children.
                std::vector<NodeId> &ck_children = tree.node(breacher).child_ids;
                ck_children.erase(std::remove(ck_children.begin(), ck_children.end(), gstar),
                                  ck_children.end());
                tree.node(P).child_ids.push_back(gstar);

                // Re-summarize bottom-up: C_k, then P (each call recomputes the
                // whole-tree DP); then refresh the depths the promotion
                // invalidated.
                (void)summarize_subtree(tree, embedder, llm, summarize_opts, breacher);
                (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
                setr::core::compute_subtree_depths(tree);
                return MaintainResult{.flattened = true};
            }
            // Flatten impossible: C_k has fewer than 2 children — promoting its
            // only child would strand it as a childless internal (the arena has
            // no node deletion). Fall through to step 2.
        }
    }

    // -----------------------------------------------------------------------
    // Step 2 — RC3 loss anomaly / flagged child → regroup that child's children
    // (ADR-0005 §4.1, ADR-0006 §3a). The candidate is the child of P with the
    // LOWEST NodeId that is flagged or whose PER-LEVEL loss exceeds 3 × the
    // median PER-LEVEL loss of P's children. Raw loss is depth-monotone
    // (ADR-0003 §4 sums one term per level), so a deeper child's raw loss is
    // inflated even when each level is clean — the anomaly gate uses the same
    // per-level convention as the baselines. When no candidate exists the
    // machine falls through to step 3.
    // -----------------------------------------------------------------------
    {
        std::vector<float> losses;
        losses.reserve(children.size());
        for (const NodeId child : children) {
            losses.push_back(per_level_loss(tree.node(child)));
        }
        const float anomaly_threshold = 3.0F * median(std::move(losses));

        bool found = false;
        NodeId candidate = 0;
        for (const NodeId child : children) {
            const Node &c = tree.node(child);
            if (!flagged_children.contains(child) && per_level_loss(c) <= anomaly_threshold) {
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
            const Node &ck = tree.node(candidate);
            if (ck.is_leaf) {
                malformed("maintain_subtree: regroup target C_k id=" + std::to_string(candidate) +
                          " is a leaf; a flagged/anomalous child must be internal");
            }
            const std::vector<NodeId> s = tree.children(candidate);
            if (s.empty()) {
                malformed("maintain_subtree: regroup target C_k id=" + std::to_string(candidate) +
                          " has no children; a childless internal is malformed");
            }

            // |S| ≥ k_min routes to the deterministic Leiden regroup (slice 4f
            // intent landed for maintenance): cluster_children_into_groups runs
            // Leiden with no arity bound — group nodes hold whatever Leiden
            // assigns (ADR-0017 §7). The LLM-facilitated clustering (existing
            // path below) stays for |S| < k_min per ADR-0006 §3d.
            if (s.size() >= 5) {
                const std::vector<std::vector<NodeId>> groups =
                    cluster_children_into_groups(tree, s, d_emb, opts.resolution);

                // No-change short-circuits (the step-2 parity contract): all
                // singletons, or exactly one group holding all of S — the cluster
                // is already one coherent block (same as the LLM path's
                // one_group_holds_all).
                const bool all_singletons =
                    std::all_of(groups.begin(), groups.end(),
                                [](const std::vector<NodeId> &g) { return g.size() == 1; });
                const bool one_group_holds_all =
                    groups.size() == 1 && groups.front().size() == s.size();
                if (all_singletons || one_group_holds_all) {
                    return MaintainResult{};
                }

                // Materialize UNIFORMLY under C_k (NOT the re-purpose shape):
                // C_k.child_ids becomes [singleton member ids + new group node
                // ids] in helper order — singleton members stay direct children
                // of C_k; every ≥2-member group becomes a new group node (text
                // "", birth embedding = members' mean) appended to C_k. P is NOT
                // touched — no P-insertion on this path.
                std::vector<NodeId> regrouped_ck;
                regrouped_ck.reserve(groups.size());
                std::vector<NodeId> new_group_nodes;  // creation order
                for (const std::vector<NodeId> &group : groups) {
                    if (group.size() == 1) {
                        regrouped_ck.push_back(group.front());
                        continue;
                    }
                    Node group_node;
                    group_node.text = "";
                    group_node.is_leaf = false;
                    group_node.own_embedding = mean_embedding(tree, group, d_emb);
                    group_node.child_ids = group;
                    const NodeId new_id = tree.add_node(std::move(group_node));
                    new_group_nodes.push_back(new_id);
                    regrouped_ck.push_back(new_id);
                }
                tree.node(candidate).child_ids = std::move(regrouped_ck);

                // Summarize bottom-up: each new group node (creation order), then
                // C_k (P is untouched — its summary stays valid); then refresh
                // depths.
                for (const NodeId new_node : new_group_nodes) {
                    (void)summarize_subtree(tree, embedder, llm, summarize_opts, new_node);
                }
                (void)summarize_subtree(tree, embedder, llm, summarize_opts, candidate);
                setr::core::compute_subtree_depths(tree);
                return MaintainResult{.regrouped = true};
            }

            // LLM-facilitated clustering (|S| < k_min, ADR-0006 §3d). A
            // malformed response after the helper's internal retry defers — the
            // tree is untouched.
            std::vector<std::vector<NodeId>> groups;
            try {
                groups = cluster_children_llm(tree, llm, s);
            } catch (const std::runtime_error &) {
                return MaintainResult{.deferred = true};
            }

            // No-change short-circuits: every group a singleton (nothing to
            // regroup) or exactly one group holding all of S (the cluster is
            // already one coherent block — re-materializing would reproduce C_k).
            const bool all_singletons =
                std::all_of(groups.begin(), groups.end(),
                            [](const std::vector<NodeId> &g) { return g.size() == 1; });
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
                             [](const std::vector<NodeId> &g) { return g.size() >= 2; });
            if (first_nonsingleton == groups.end()) {
                malformed("maintain_subtree: regroup short-circuit violated — no "
                          "non-singleton group materialized");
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
                const NodeId new_id = tree.add_node(std::move(group_node));
                new_group_nodes.push_back(new_id);
            }

            // Re-purpose C_k: the FIRST non-singleton group's members, then the
            // singleton members in their original relative order (members of the
            // other non-singleton groups now live under their new group nodes).
            std::vector<NodeId> repurposed_ck = *first_nonsingleton;
            for (const NodeId member : s) {
                const bool singleton = std::any_of(groups.begin(), groups.end(),
                                                   [member](const std::vector<NodeId> &g) {
                                                       return g.size() == 1 && g.front() == member;
                                                   });
                if (singleton) {
                    repurposed_ck.push_back(member);
                }
            }
            tree.node(candidate).child_ids = std::move(repurposed_ck);

            // The other non-singleton groups' new nodes join P as new siblings
            // of C_k.
            std::vector<NodeId> &p_children = tree.node(P).child_ids;
            p_children.insert(p_children.end(), new_group_nodes.begin(), new_group_nodes.end());

            // Summarize bottom-up: each new group node (creation order), then
            // C_k, then P (each call recomputes the whole-tree DP); then refresh
            // depths.
            for (const NodeId new_node : new_group_nodes) {
                (void)summarize_subtree(tree, embedder, llm, summarize_opts, new_node);
            }
            (void)summarize_subtree(tree, embedder, llm, summarize_opts, candidate);
            (void)summarize_subtree(tree, embedder, llm, summarize_opts, P);
            setr::core::compute_subtree_depths(tree);
            return MaintainResult{.regrouped = true};
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// maintenance_sweep recursion
// ---------------------------------------------------------------------------

void sweep_from(Tree &tree, const setr::core::Embedder &embedder, const TargetLLM &llm,
                const MaintainOptions &opts, const Calibration &cal, NodeId P,
                std::unordered_set<NodeId> &flagged) {
    const Node &p = tree.node(P);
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
    const Node &p_now = tree.node(P);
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

    const MaintainResult result = maintain_subtree(tree, embedder, llm, opts, P, flagged);
    if (result.restructure_needed) {
        flagged.insert(P);
    }
}

}  // namespace

bool needs_maintenance(const Node &node, const Calibration &cal, const MaintainOptions &opts) {
    // The RC4 gate (ADR-0006 §3): either metric leg breaching its calibrated
    // baseline. The loss leg compares the node's PER-LEVEL loss (raw loss
    // divided by subtree_depth + 1) against the per-level loss_baseline — raw
    // loss is monotone in subtree depth (ADR-0003 §4 sums one term per level),
    // so a deep subtree would breach even when every level is clean. A node
    // with an empty fidelity (a leaf, or a node the DP has not touched)
    // contributes norm 0 — never gated by the fidelity leg. The arity leg was
    // removed (ADR-0017 §7): a wide node is not a budget hazard under the heap
    // retrieval model, so an over-arity parent is NOT automatically due.
    float fidelity_norm_sq = 0.0F;
    for (const float v : node.fidelity) {
        fidelity_norm_sq += v * v;
    }
    return per_level_loss(node) > opts.lambda_loss * cal.loss_baseline ||
           std::sqrt(fidelity_norm_sq) > opts.lambda_fid * cal.fidelity_baseline;
}

MaintainResult maintain_subtree(Tree &tree, const setr::core::Embedder &embedder,
                                const TargetLLM &llm, const MaintainOptions &opts, NodeId P,
                                const std::unordered_set<NodeId> &flagged_children) {
    // Guard clauses, before any LLM call or tree mutation. P must exist:
    // Tree::node(P) throws std::out_of_range (a std::logic_error subclass) for a
    // nonexistent id — propagated as-is (documented in the header).
    const Node &p = tree.node(P);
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
    const SummarizeOptions summarize_opts{
        .epsilon = opts.epsilon, .k_anchor = opts.k_anchor, .alpha = opts.alpha};

    // Layer Invariant transitional guard (ADR-0018 §5, S1b): a pure leaf-parent
    // has no internal children to flatten or regroup — Flatten cannot fire (no
    // grandchildren to promote) and Regroup's fail-fast throw (a flagged/anomalous
    // child must be internal) becomes a silent skip. RC2 (step 3) still runs.
    // Mixed parents are NOT skipped — the guard protects only pure leaf-parents.
    const std::vector<NodeId> children = tree.children(P);
    if (is_leaf_parent(tree, P)) {
        // Pure leaf-parent: skip steps 1-2 and fall through to Step 3 (RC2).
    } else {
        // Mixed parent: run steps 1-2 (Flatten + Regroup); a structural step that
        // fires returns immediately, otherwise fall through to Step 3 (RC2).
        if (const std::optional<MaintainResult> r = flatten_and_regroup(
                tree, embedder, llm, summarize_opts, opts, P, children, flagged_children, d_emb);
            r) {
            return *r;
        }
    }

    // -----------------------------------------------------------------------
    // Step 3 — RC2 re-summarize attempts (ADR-0005 §4.2, ADR-0006 §3b-§3c): N = 2
    // attempts to drive ||fidelity(P)|| below the local-sibling-median floor
    // 1.5 × median({ ||fidelity(C_i)|| : children of P }). Each attempt recomputes
    // the whole-tree DP, so P's fidelity is fresh at every check; a truncated
    // summary counts as a failed attempt (lossy by construction).
    // -----------------------------------------------------------------------
    std::vector<float> norms;
    norms.reserve(children.size());
    for (const NodeId child : children) {
        norms.push_back(fidelity_norm(tree.node(child), d_emb, "maintain_subtree: RC2 floor"));
    }
    const float floor = 1.5F * median(std::move(norms));

    const SummarizeResult first = summarize_subtree(tree, embedder, llm, summarize_opts, P);
    if (!first.truncated && fidelity_norm(tree.node(P), d_emb, "maintain_subtree: RC2") < floor) {
        return MaintainResult{};
    }
    const SummarizeResult second = summarize_subtree(tree, embedder, llm, summarize_opts, P);
    if (!second.truncated && fidelity_norm(tree.node(P), d_emb, "maintain_subtree: RC2") < floor) {
        return MaintainResult{};  // truncated stays false here by the guard
    }
    return MaintainResult{.truncated = second.truncated, .restructure_needed = true};
}

void maintenance_sweep(Tree &tree, const setr::core::Embedder &embedder, const TargetLLM &llm,
                       const MaintainOptions &opts, const Calibration &cal) {
    if (tree.empty()) {
        return;  // an empty arena has no root to walk
    }
    std::unordered_set<NodeId> flagged;
    sweep_from(tree, embedder, llm, opts, cal, tree.root(), flagged);
}

}  // namespace setr::maintain
