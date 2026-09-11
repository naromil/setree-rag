# ADR-0009: Node Data Model and Update Strategy — Own-Embedding per Node, Whole-Tree Canonical DP

**Status:** Accepted
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0003 §3's open data-model question (what exactly each node stores so the additive DP is embedder-free).
**Amended by:** ADR-0018 §2 (descent rule — retired 2026-08-26; the DP stays whole-tree per §2 below); ADR-0023 D5 (subtree_depth is set at creation — no whole-tree depth pass runs in the maintenance path).

## Context

ADR-0003 §3 defined the additive fidelity/loss DP but left the node data model open. The original slice-2 design stored `children_embeddings` (a vector of the children's embeddings) on each parent so the DP could read children embeddings without calling the embedder. In slice-4b grilling the user locked a different model: each node stores ONLY its own embedding, and a parent derives its children's embeddings through the arena (child_ids → child.own_embedding). This ADR records that model plus the update strategy chosen at implementation time.

## Decisions

### 1. Each Node stores exactly one embedding: its own

`Node.own_embedding` (single `core::Embedding`) is the only embedding on a node. A parent reads any child's embedding as `tree.node(child_id).own_embedding`. The fidelity DP becomes pure arithmetic over stored state — zero embedder calls during propagation. Rejected: (A) keeping a children_embeddings list on each parent — redundant with the arena, two places to keep in sync on every shape change, and it made the persisted schema heavier. The arena already provides exactly the same data; the list was the redundancy.

### 2. Update strategy — whole-tree canonical recompute

Every shape or content change (insert_leaf, a successful summarize, a maintain_subtree flatten/regroup, each build_tree level, and build_tree completion) is followed by `core::compute_fidelity_loss(tree, d_emb)` — the WHOLE tree, not the affected path. Rationale: it keeps exactly one copy of the ADR-0003 §3–§4 recurrence (a path-local recompute would be a second implementation that can diverge), and the O(|tree| · d_emb) cost is negligible on the offline maintenance path — this function is never on the 1000ms query path. Leaves are 0/0 by construction (a leaf is its own representative: fidelity = 0 vector, loss = 0).

### 3. subtree_depth field

`Node.subtree_depth` (uint32): the max root-to-leaf path length below the node (leaf = 0; internal = 1 + max over children). **Set at creation** (ADR-0023 D5): a leaf is 0, the born root of an empty-tree insert and a carried-singleton wrapper are 1, and `create_parent` writes 1 + max(child depths) (`libs/core/include/setr/core/tree_node.hpp:34-41`). Persisted in the store (nodes.subtree_depth). **Superseded by ADR-0023 D5:** the earlier claim that the field is maintained by `core::compute_subtree_depths(tree)` — a post-order whole-tree pass re-run after every shape change — no longer holds; no whole-tree depth pass runs in the maintenance path (insert_leaf, build_tree, maintenance_pass, incremental_rebuild), and the legacy pass survives only for `apps/playground` and the core tests (`libs/core/src/fidelity.cpp:134-193`). The RC4 depth-anomaly trigger it fed (ADR-0005 §4 amendment) is retired with ADR-0021/0023.

### 4. Fail-fast contract

`compute_fidelity_loss` throws std::logic_error on an unset or wrong-dimension own_embedding (internal node or child), std::invalid_argument on d_emb == 0 (would silently degenerate every fidelity), and returns cleanly on an empty tree.

## Consequences

1. The DP is deterministic and embedder-free; tests hand-verify the arithmetic (insert_leaf_test, summarize_subtree_test, build_tree_test).
2. Schema impact: the store's `children_embeddings BLOB` column became `own_embedding BLOB` (slice-4b commit dff4e6f); v0 has no migrations.
3. The whole-tree recompute means a maintenance pass touching k subtrees costs O(k · |tree| · d_emb) — accepted for v0 scale; a path-local recompute is a possible optimization if profiling ever demands it, done by inlining the recurrence into maintain (currently deliberately not duplicated).
4. subtree_depth gives the maintainer its balance signal: balance is a TREND (similar leaf depths), enforced by the depth-anomaly trigger, not a hard invariant.
