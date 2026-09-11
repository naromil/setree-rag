# ADR-L: SETree Capability Decision — Semantic Embedding Approach

**Status:** Sections 1, 2, 3, 6 Accepted (Section 2 amended by ADR-0017 — tree cut → tree cover, per-child heap retrieval, carry model). Sections 4, 5 Superseded by ADR-0003.  
**Date:** 2026-07-29  
**Source:** Session `ses_05a7` — grilling-with-docs interview  

## Context

SETree is a retrieval algorithm that organizes a user knowledge base into a hierarchical summary tree (RAPTOR-style). At query time, the retrieval produces a **tree cover** — a set of selected nodes whose subtrees cover every leaf at least once (at-least-once, with intentional overlap; supersedes the antichain tree cut — see the amendment to §2 and ADR-0017). The central algorithmic question is: **given a prompt, which child of a selected node should be expanded next — where is the parent least capable in the direction the prompt cares about?**

This ADR records the decisions made during a grilling session that explored the design space. Several paths were proposed, evaluated against the 1000ms query-time budget and the cloud-API deployment target, and ultimately abandoned.

---

## Decisions

### 1. Node content: hierarchical summaries (RAPTOR-style)

Leaves hold atomic facts from the knowledge base. Internal nodes hold LLM-generated summaries of their children's content. The tree is built via recursive clustering + summarization (RAPTOR's GMM-soft-clustering approach, or a successor like Ψ-RAG's hierarchical merging).

*Alternatives rejected:* independent-but-general facts per node (the parent is authored independently of its children, making the "information loss" question ill-defined).

### 2. Retrieval: tree cover with every-leaf-covered-at-least-once invariant

This section reflects the amended design (ADR-0017): the original formulation — the antichain tree cut, the per-node binary "capable" decision, and the budget-collapse machinery — is superseded. Retrieval is now per-child greedy selection from a single global best-first heap, with a carry model for budget handling. The text below reflects the amended design; ADR-0017 is the consolidated record.

The retrieval is a single global best-first heap over the tree, seeded by the root:

- Select the root first; push its children.
- Each step: pop the child with the highest `capability(P, C_i, q)` — the direction in which its parent is *least* capable — select it, push its children (if internal), and run carry-compaction.
- Stop when the Context Budget is exhausted, or when the best remaining heap child scores below the optional quality floor τ (the heap is sorted descending — if the top is below, all are, so popping stops entirely).

Invariant: every leaf is covered at least once. The deepest selected ancestor of any leaf is either the leaf itself (in the result) or an internal node with at least one unselected child (not carried, hence in the result). The old "exactly one selected node per root-to-leaf path" (antichain) is superseded: an ancestor and its descendant can coexist during partial expansion, and that overlap is intentional layered detail, not duplication.

**Carry model (replaces the budget collapse):** the selected set is always a connected component from root. A node is **carried** iff all its children are selected — derived, not a mutation. Carried nodes stay selected (keeping the connected component) but are hidden from output: the final tree cover is `selected \ carried` — leaves plus internal nodes with at least one unselected child. Leaves are never carried (no children to take over coverage).

**Pre-commit budget check (carry-aware):** popping a child C_i computes `delta = tokens(C_i) − (P newly carried ? tokens(P) : 0)` and commits (select C_i, carry P if applicable, push C_i's children if internal) iff `result_tokens + delta ≤ max_tokens`; otherwise C_i is discarded — no mutation to undo. Selecting C_i can newly carry at most ONE node — its immediate parent P, because C_i is a child of exactly one node — so the token delta is always at most two nodes and there is no cascade.

The check is a strict-or-equal saving given the maintenance-time size constraint that a parent summary's token size never exceeds the sum of its children's (`estimate_tokens(summary(P)) ≤ Σ estimate_tokens(child_i.text)`, enforced at summarization time in `libs/maintain`), which makes the hierarchy budget-monotone. Degenerate last resort: the root is always selected first; if `tokens(root) > max_tokens`, return `{root}`. Details are documented in `libs/core/include/setr/core/tree_cover.hpp`.

*This differs from RAPTOR (collapsed tree retrieval from all levels in parallel — its authors abandoned greedy top-down descent as consistently worse), GraphRAG (prunes irrelevant branches), and standard beam-k traversal.*

### 3. Capability definition: response-difference (B3, RUMS-style)

Capability = the property that using a node's summary as context produces responses that do not materially differ from using the full subtree leaves. Formally, conditional mutual information `I(response; leaves | summary, prompt)` is below a threshold τ.

This was the user's original intuition — "semantic difference × relevance to the prompt" — formalized as RUMS's conditional MI.

*Alternatives rejected:*
- (A) Intrinsic fidelity (capability is a static node property, modulated by prompt-relevance at query time via a separate gate). Rejected because it's GraphRAG's approach, not novel.
- (B1) Output-divergence with surrounding context. Rejected due to circularity (the rest of the cut depends on other capability decisions).
- (B2) QA-utility. Rejected because the QA-pair-generation pipeline is a separate project.

### 4. Capability prediction: PCA-based semantic embedding (no distillation, no graph)

**This is the central decision.** After considering and rejecting two richer alternatives, the design settles on a lightweight semantic-signal approach:

- **At maintenance time**, for each node, compute Δ-vectors = `emb(leaf_i) - emb(node_summary)` for every leaf in the subtree. Run PCA over the Δ-set → top-k basis vectors (the directions of maximal information loss). Store `(PCA_basis, fidelity_vector)` on the node — where `fidelity_vector ∈ ℝᵏ` captures the variance along each PC direction.

- **At query time**, project the prompt embedding into the node's PCA basis: `prompt_proj = Uᵀ · emb(prompt)`. Compute capability as `dot(fidelity_vector, |prompt_proj|) < τ` — i.e., "how much of what this prompt cares about was lost from the summary?" A high score means the summary lost information along directions the prompt cares about → expand.

#### Why not distillation (abandoned path)

The research brief identified RUMS (2026) as direct prior art for response-aware memory selection. RUMS proves that computing response-difference at query time is infeasible and requires distillation into an offline-trained cheap classifier. The session initially adopted this approach (design choice (b)).

However, distillation requires:
- A label-generation pipeline (L1: synthetic probe prompts, 2× target-LLM calls per label)
- A training pipeline and classifier infrastructure
- Periodic re-labeling as the KB changes
- Accepting RUMS's ~0.39 Pearson ceiling on utility prediction

The PCA-based semantic approach replaces the distilled classifier with a deterministic geometric computation: the dot product between the prompt projection and the fidelity vector in PCA space. This is sub-millisecond per node and requires no training data, no offline infrastructure, and no target-LLM calls.

The cost is losing the learned correction between embedding-space distance and actual response-difference. The approach assumes that embedding-space alignment (how much the prompt aligns with the directions of information loss) is a sufficient proxy for response-difference. RUMS's 0.39 Pearson correlation suggests this proxy is noisy, but for a query-time budget of 1000ms and a cloud-API deployment target (where LLM calls dominate latency), the simplicity and determinism of the geometric approach outweigh the accuracy gap.

#### Why not graph-based logical distance (abandoned path)

A public concept graph (ConceptNet, Wikipedia entity graph) was considered as a cheap logical-distance oracle between prompt entities and Δ entities, potentially stronger than cosine similarity.

Rejected because:
- **(A) User-specific knowledge is invisible.** Public graphs cover general knowledge ("Python is a programming language") but not user-specific facts ("User disagreed in the last meeting," "User's project uses PostgreSQL"). The graph signal is silent for the most query-critical parts of the KB.
- **(B) Entity extraction + resolution adds latency and fragility at query time.** NER, entity linking, and graph traversal (10 nodes × 3 lost concepts × 3 prompt entities = 90 shortest-path computations) stress the 1000ms budget.
- **(C) The Δ is a statement-level signal, not entity-level.** Information loss is about lost facts with relationships, not just lost entities. Graph distance captures entity relevance but not predicate/relationship relevance.
- **(D) Graph distance predicts logical relevance, not response-difference.** These are different things (a concept can be logically relevant but already inferable from the summary).

If a task-specific graph is ever needed, the PCA basis over Δ-vectors already functions as one — it captures the local semantic geometry of information loss within the KB, which is more relevant than any public graph for user-specific content.

### 5. Fidelity formulation: (D3) learned latent dims via PCA over all leaf Δ-vectors

The fidelity vector is built by:
1. Computing Δ_i = emb(leaf_i) - emb(node_summary) for every leaf in the subtree.
2. PCA over the Δ-set → top-k principal components (the directions that capture the most variance in information loss across leaves).
3. `fidelity_vector ∈ ℝᵏ` = the variance or projection magnitude along each PC direction.

This gives a fixed-dimensionality representation (k=5-10) per node, independent of leaf count, capturing the dominant modes of information loss.

*Alternatives rejected:*
- (D1) Per-child fidelity dims (one dimension per direct child). Rejected because it misses cumulative loss through deep subtree chains — a child's summary may itself be lossy, and that loss is invisible at the parent level.
- (D2) Canonical aspect axes (recall/precision/recency). Rejected because the ontology is arbitrary and may not fit the data; the tree's own geometry should determine the dimensions.
- (G1) Per-leaf Δ-magnitude vector (raw store of all leaf distances). Rejected because leaf count varies per node and query-time cost scales O(|leaves|).
- (G2-per-node) PCA per node in a node-specific basis. Rejected because cross-node comparison is incoherent (a dot-product threshold of 0.7 means different things in different bases). (G2-global) — a single global PCA basis across all Δ-vectors — avoids this and allows a unified capability threshold.

### 6. Online invariant: target LLM never invoked at query time

The capability decision uses only cheap features: the prompt embedding and each node's stored `own_embedding` / `fidelity` / `loss` (`libs/core/src/capability.cpp:41-57`). No forward passes through the target LLM. This is the binding constraint that enables the 1000ms budget. *(The historical feature list named a precomputed PCA basis and a precomputed fidelity vector — superseded: there is no PCA in v0, ADR-0003 §1.)*

---

## Abandoned Paths Summary

| Path | Proposed in | Reason Abandoned |
|---|---|---|
| **Distillation (RUMS-style offline classifier)** | Q3 | Requires label-generation pipeline (expensive LLM calls), training infrastructure, periodic re-labeling. PCA-based geometric approach is simpler and zero-training. |
| **Graph distance (ConceptNet / Wikipedia entity graph)** | User after Q7c | User-specific knowledge invisible to public graphs; entity extraction adds latency; predicts logical relevance not response-difference. |
| **Network-internal Δ (target-LLM activation probing)** | User Q6 | Incompatible with cloud API deployment (activations not accessible) |
| **RAPTOR collapsed tree (parallel retrieval from all levels)** | Research brief | Loses the tree-cut invariant; design would be indistinguishable from RAPTOR. |
| **RAPTOR beam-k tree traversal** | Research brief | Different mechanism than tree cut; no every-leaf-represented invariant. |
| **GraphRAG Dynamic Community Selection (cheap relevance rating)** | Research brief | Not response-aware; collapses to existing prior art. |
| **Per-child fidelity (D1)** | Q6 | Misses cumulative loss across hierarchical levels. |
| **Canonical aspect axes (D2)** | Q6 | Arbitrary ontology that may not fit the data. |
| **Node-vs-children fidelity comparison** | Q7 follow-up | Misses loss that compounds across hierarchical levels; requires recursive composition. |

---

## Consequences

1. **The PCA-based semantic approach is the simplest path to a working system.** No training pipeline, no labeling infrastructure, no target-LLM calls at maintenance or query time (beyond summary generation, which RAPTOR already does).

2. **Accuracy ceiling is unknown but likely below distillation.** The approach assumes embedding-space alignment is a sufficient proxy for response-difference. RUMS's 0.39 Pearson for embedding-only signals is a warning that this proxy is noisy. The tree-cover invariant mitigates this — wrong stops are less catastrophic because every leaf's topic still has at least one representative (coverage is at-least-once) — but false positives (not expanding when the summary is genuinely lossy for this prompt) will occur. The cover-at-least-once invariant and the heap's selective expansion also bound the cost of a wrong score: a wrongly high-scoring child only wastes budget on a stale summary; a wrongly low-scoring child is simply never popped — nothing is silently dropped.

3. **The PCA basis is per-node, not global.** This means cross-node threshold comparison is not directly meaningful. Either a global PCA basis must be used, or per-node thresholds must be calibrated. Global PCA is recommended for v0.

4. **KB updates require fidelity recomputation.** When leaves change, the per-node PCA must be recomputed for the affected node and its ancestors (adRAP-style upward propagation). This is bounded and parallelizable, unlike full tree rebuild.

5. **The graph idea may return as a classifier feature if distillation is revisited.** The strongest path is: v0 = PCA semantic approach, log (node, prompt, decision, actual response), v1 = train a distilled classifier using the logged data, with graph distance and PCA alignment both as input features.

---

## References

- RAPTOR: Sarthi et al., ICLR 2024 — hierarchical summary tree, collapsed retrieval
- RUMS: Fisher et al., arXiv 2604.14473, 2026 — response-aware memory selection via conditional MI, distillation
- GraphRAG Dynamic Community Selection: Potts, Microsoft, Nov 2024 — greedy top-down relevance rating
- adRAP / EraRAG — incremental tree maintenance with bounded propagation
- ADR-0017 — hard arity cap removal (amends §2: tree cut → tree cover, heap retrieval, carry model)
- Session transcript: `session-ses_05a7.md`
