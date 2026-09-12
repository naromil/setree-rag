# SETree

SETree (short for Selective Expansion Tree) is a retrieval algorithm for LLMs that organizes a user knowledge base into a hierarchical summary tree and, at query time, produces a coherent context by selecting a **cover** through that tree — greedily expanding, from a global best-first heap, the child whose parent is least capable in the direction the prompt cares about, until the context budget is reached.

## Code mapping

The product name is **SETree** (Selective Expansion Tree), and the internal code identifier is `setr` (CMake targets `setr_core`, namespaces `setr::core`). Use "SETree" in prose; follow the code slug `setr` in code. The repository directory intentionally keeps its historical name `tree-rag` — the folder is deliberately not renamed. `apps/server` is the merged Bun+TypeScript app (package `setr-server`; ADR-0026, amended) with three role positionals — the default run is the stdio MCP server, `inspect` runs the one-shot diagnostics inspector, `host` serves the loopback web UI + chat — all over the C++ engine embedded in-process via `bun:ffi` (`apps/server/native/` → `libsetr-engine.so`). `src/cli.ts`/`src/store.ts`/`src/inspect.ts` own the parse/load/format seams, `src/mcp/` the MCP protocol and tool registry, `src/engine/` the bun:ffi engine adapter, the Bun Worker that runs `maintenance_run`, and the maintenance-cadence driver (ADR-0027), `src/host.ts` the HTTP host, `src/chat/` (config, agent, guardrails) and `src/chat_cli.ts` the chat mode — see ADR-0025 (amended) — and `public/` the served single-page UI.

## Language

### Tree structure

**Knowledge Base**:
The user-specific factual content the system is retrieving from. Organized as a hierarchical summary tree at index time.
_Avoid_: corpus, document store, database (the DB term is reserved for the storage layer, not the conceptual content).

**Node**:
A tree vertex that holds a summary. Internal nodes have children; the root has no parent; leaves hold atomic facts.
_Avoid_: vertex.

**Leaf**:
The most concrete node in a subtree. Holds an atomic fact directly from the knowledge base. Never carried (no children to take over coverage); every leaf is covered at least once by any tree cover.
_Avoid_: atomic node, base unit.

**Summary**:
The textual content of an internal node, generated from its children's content at maintenance time. RAPTOR-style: a representative rewrite, not just a concatenation.

**Root**:
The single topmost node of the tree. Holds the holistic portrait of the user. Always selected — it seeds the heap traversal — and serves as the degenerate last resort: when its own summary exceeds the budget, the cover is `{root}`.

**Leaf-Parent**:
An internal node whose children are all leaves. Insert always attaches a new leaf directly to a leaf-parent — no descent decision, no threshold.
_Avoid_: leaf-node, terminal parent.

**Branch-Parent**:
An internal node whose children are all internal nodes. Branch creation is maintenance's sole authority; insertion is globally sibling-placed (not level-by-level descent).
_Avoid_: branch node, internal parent.

**Layer Invariant**:
Every internal node is either a leaf-parent or a branch-parent — its children are homogeneous in type (all leaves or all internal). Build satisfies this naturally; insert and maintenance must preserve it. See ADR-0018.
_Avoid_: homogeneous children rule, type constraint.

**Carried-Singleton Wrapper**:
A 1-child internal node created over a carried-forward singleton leaf so a branch-parent's children stay homogeneous (Layer Invariant). Carries the leaf's text and embedding (coverage preserved; the duplicate-text window is permanent by design — ADR-0020), zero fidelity, and is never summarized (no LLM call). Created when the singleton leaf becomes a child of a branch-parent — in practice only at the degenerate/cap root, since a carried singleton does not rejoin a community (Leiden merge gains for an isolated vertex tend to be ≤ 0), though this is not a proven guarantee. In the incremental rebuild, wrappers are **not distinguished** from other internal nodes during community detection, but are still created normally to preserve the Layer Invariant.
_Avoid_: shim node, proxy node.

### Insertion

**Placement Rule** (supersedes Descent Rule):
The global placement rule for a new leaf in a non-empty tree. Scan every leaf `L` for `argmax_L cos(new_emb, emb(L))` over `leaf.own_embedding` (tie → lowest leaf `NodeId`), find `P = parent(L_best)`, and attach the new leaf as a sibling under `P`. This is a whole-tree leaf scan, NOT level-by-level descent; `O(N_leaves·d_emb)`. Insert creates no branch structure: the only internal nodes it can create are the born root on an empty tree and the leaf-root wrap — a legacy single-leaf-build tree (a leaf root) is wrapped in a fresh 1-child internal frame on the next insert (ADR-0024 §1). Branch creation is maintenance's sole authority (Leiden re-clustering). LLM-free and deterministic. The former level-by-level greedy descent (`C_best = argmax_i cos(new_emb, emb(C_i)+fid(C_i))` per branch-parent, ADR-0018 §2) is retired (the only surviving use is the experimental `InsertOptions::descent` working copy — default false, `bench-insert --descent-placement` — explicitly NOT ADR-supported with the HIT oracle); the historical term **Descent Rule** refers to that retired rule. See ADR-0018 (superseded).
_Avoid_: insertion walk, anchor walk (the maintenance-time summarizer anchor search — a different mechanism).
### Retrieval

**Tree Cover**:
A set of selected nodes whose subtrees cover every leaf at least once. NOT an antichain — an ancestor and its descendant can coexist (layered detail). Carried nodes (all children selected) are hidden from output. Supersedes Tree Cut.
_Avoid_: connected component, retrieved set, hit list, tree cut (superseded).

**Carried**:
An internal node P is carried iff all its children are selected. Carried nodes stay selected (keeping the connected component from root) but are hidden from output. Leaves are never carried. Carry is derived, not a mutation.
_Avoid_: deselected, collapsed (superseded terms from the old rollback model).

**Tree Cut** (superseded):
The historical retrieval result — an antichain where every root-to-leaf path has exactly one selected node and every leaf is represented by exactly one of its ancestors. Superseded by Tree Cover (ADR-0017).

**Quality Floor**:
An optional per-child capability threshold τ. When the best remaining heap child scores below τ, popping stops (the heap is sorted descending — if the top is below, all are). Default: no floor — budget-only stopping.
_Avoid_: capable (superseded as standalone term), sufficient, good-enough.

**Capability Score**:
A scalar computed at query time for a (parent, child) pair: `capability(P, C_i, q) = dot(q_unit, emb(C_i) + fid(C_i) − emb(P)) + β · per_level_loss(P)` — the directional term uses unit consensuses (`emb(C_i) + fid(C_i) = m̂(C_i)`, ADR-0003 §2–§4 amendment). The per-child formula picks the specific child whose direction the prompt cares about. (The old relation — `dot(q_unit, fidelity(P))` is the mean of the per-child directional terms — is superseded: normalization breaks mean-linearity.) `β` is a placeholder (default 1.0) until re-tuned for the raw per-level loss scale and the spherical loss scale (no `loss_baseline` normalization).
_Avoid_: utility, relevance score.

### Fidelity (build-time per-node signal)

**Fidelity**:
A single ambient embedding-vector-valued property of a tree node, of dimension `d_emb` (the embedder's ambient dimensionality, fixed across all nodes). Represents the node's directional drift from its children's unit consensus: `fidelity(P) = m̂(P) − emb(P)`. Zero fidelity ⇒ the summary direction equals the consensus direction (the summary embedding is unit and collinear with the children's consensus). Computed at maintenance time, propagated upward via additive DP, updated incrementally on KB churn. See ADR-0003.
_Avoid_: drift vector (drift is a colloquial synonym for the geometric concept; fidelity is the canonical name in the ADRs), loss vector (loss is the separate scalar — see below), PCA-fidelity (PCA was abandoned).

**Centroid**:
A node's leaf-centroid — `emb(P) + fid(P)` — a DERIVED quantity, NOT stored on the Node (ADR-0003). Under the spherical recurrence (ADR-0003 §2–§4 amendment) `emb(P) + fid(P) = m̂(P)`, the node's **unit consensus vector**: the recursion is `m̂(P) = norm(mean_i m̂(C_i))` (zero vector when ‖m(P)‖ < 1e-6; leaves: m̂ = own_embedding, since fidelity = 0). The old identities — a centroid equals the (size-unweighted) mean of its children's centroids, and the mean of the subtree's leaf own_embeddings — are historical: magnitude is discarded at each level. Used to cluster at build time (ADR-0019: each level's Leiden graph runs over centroids, LLM-free) and historically as the `leaf_centroid` selection quantity in the retired Descent Rule (ADR-0018: `emb(C_i) + fid(C_i)`) — insertion now scans leaf `own_embedding` directly; the per-child capability score (ADR-0017 §3……

**Loss**:
A non-negative scalar carried alongside each node's fidelity. `loss(P) = ||fidelity(P)|| + max(0, 1 − ||m(P)||) + mean_i loss(C_i)` — the `max(0, 1 − ‖m(P)‖)` term is the explicit per-level angular dispersion of the children's consensuses. Monotone in subtree deviation; additive through the DP. Catches the pathological symmetric-centroid failure mode that the fidelity vector alone cannot (when leaf drifts cancel out but total information loss is large). Because the DP form is a sum over levels it is monotone in subtree depth; consumers therefore use it normalized per level at use time — `per_level_loss(P) = loss(P) / (subtree_depth(P) + 1)` (ADR-0006 §1, Option B). No baseline normalization — `loss_baseline` is removed. See ADR-0003 §4.
_Avoid_: error, spread, magnitude (the magnitude of fidelity is its own quantity).

**Faithfulness**:
`faithfulness(P)=100·cos(emb(P),centroid(P))` — percentage of P's summary not wrong / grounded in its leaves (centroid); -100% anti-correlated .. 100% nothing wrong; 0% orthogonal; unknown when centroid cancels; empty/zero fidelity ⇒ 100 (for a DP-populated tree that is exactly the leaves); does NOT mean world-truth; median healthy ~84%. Pure cosine between emb(P) and centroid(P)=emb(P)+fid(P) (ADR-0003).
_Avoid_: confidence (superseded), accuracy, correctness.

**Offset-Aware Summarization**:
A maintenance-pipeline requirement: when an AI maintainer generates a parent summary from children's summaries, the prompt to the summarizer takes each child's fidelity vector as input and the resulting summary counters the known biases/loss-directions of each child. See ADR-0001 §3 consequence; clarified in ADR-0003; concrete template specified in ADR-0005 §3.
_Avoid_: bias-corrected summary, fid-guided summary.

### Maintenance (incremental, HIT-oracle)

**Affected Area**:
The set of members of a Clustering Level whose structural result may change on the next pass: a member with no old record position (a newly inserted leaf, a newly created parent, or a newly carried singleton) or whose clustering centroid differs component-wise from the persisted record (exact `!=`). Level 0's members are the leaves, whose centroids are immutable, so there the member-id comparison alone decides. Graph patching is `O(level_size · d_emb)` per affected level.
_Avoid_: relevant part (vague), impacted region.

**Dirty Level**:
A Clustering Level is dirty iff its member set changed or any member's clustering centroid differs component-wise from the persisted record (exact `!=`); level 0 is dirty iff its `member_ids` differ from the sorted leaves. A level-0 member-id equality returns immediately without touching the tree (every level is clean by always-upward propagation). Otherwise a level > 0 with no affected member is a clean stop — the old oracle records at and above it are copied and the loop ends. That stop is NOT reachable for today's insert-driven passes: entering the per-level loop means level 0's member set changed, so level 0 rebuilds — the piece holding the new leaf is re-created, or the leaf is carried as a singleton — and that fresh arena id has no old position at level 1, so affectedness propagates upward to the root. It is kept for future mutation kinds (deletion, persisted-centroid churn) where an upper level can go clean.
_Avoid_: dirty community, changed level.

**Clustering Level**:
One iteration of the incremental rebuild loop (level 0 = leaf members, level 1 = parents + carried singletons, …). Distinct from **Height** (`Node::subtree_depth` = longest edge distance to a leaf). A node with `height(C_i) < height(P)-1` has interval presence on every Clustering Level in `[height(C_i), height(P)-1)` as a single id; if it joins a plural community at `L_mid`, its presence above `L_mid` is deleted (represented by its parent).
_Avoid_: level (ambiguous), tree depth when you mean clustering iteration.

**Height**:
`Node::subtree_depth` — longest edge distance from this node to any leaf in its subtree. Set at node creation (1 + max child depth; wrappers and the born root of an empty-tree insert are 1); no whole-tree depth pass runs in the maintenance path. Used to define interval participation across Clustering Levels. The rebuild's level cap no longer derives from it: the loop stops at the fixed `kMaxLevels` (16) on the Clustering Level index (`level + 1 == kMaxLevels`), plus the no-progress guard that fires when the community count fails to decrease.
_Avoid_: depth alone, level.

**Hierarchy State**:
Per-Clustering-Level HIT oracle state (`setr::core::PerLevelHierarchyState`) persisted in SQLite alongside `nodes/edges/root`. Each level records its `member_ids` (the level's members — the dirty test's input), `member_centroids` (levels ≥ 1 — the clustering centroids the kNN/Leiden ran on), `parent_ids` (the node representing each final community — the next level's members), the pre-`natural_subcluster` `leiden_assignment`, the final `community_assignment`, the kNN adjacency, and `height`; it drives the per-level dirty test and affected-community recomputation, but never defines `Tree` parent `child_ids`. Stored atomically with `save_tree_with_hierarchy`; a legacy record (missing `member_ids`) loads as empty, so the next pass full-rebuilds.
Its `member_ids`/`parent_ids` are the NODE IDS OF THE ARENA THAT SAVED IT, and a `load_tree` rebuilds a dense arena instead — so `load_hierarchy_state` takes the caller's arena plus an `OracleIdSpace` (`SavedArena` = identity, `LoadedTree` = by ascending rank) and CHECKS that claim's shape: row count for `LoadedTree`, stored-id range for `SavedArena`. That check catches the wrong enum for an arena of the wrong provenance but is not a provenance proof — a same-size different arena passes `LoadedTree`, a larger different arena passes `SavedArena` — so the caller still owns knowing which arena it holds. A caller must never re-derive the space: the ids it returns are compared against the caller's live arena (the level-0 clean skip, the affected-community test, the parent-reuse match), and a wrong reading silently makes every id name a different node.
_Avoid_: graph (use per-level kNN graph), community cache.

**Natural Subcluster**:
Recursive Leiden post-step after the first Leiden per Clustering Level, run on the induced complete graph (`k=m-1`) of each community's members while Leiden makes progress (`≥2 pieces` and largest `< original`). Provides the final community partition for that Clustering Level. In the incremental path it reruns per affected community: a community whose member set, old Leiden community, and affected status are all unchanged reuses its old final groups; a changed community reruns via the exact internal recursion.
_Avoid_: sub-community split, forced split.

**Empty Node**:
A newly created internal node whose summary could not be reused. Has `text=""`, `own_embedding = mean(child own_embeddings)`, `subtree_depth` set, fidelity pending. Reuse is faithfulness-gated on two candidates: the identical-children fast-path — when all children carry the same NON-empty text, the shared text and embedding are copied verbatim, faithfulness-gated ≥ `faithfulness_threshold` — and the former-parent candidate list. The identical-children fast-path is ACTIVE; the former-parent candidate list is DISABLED (`kFormerParentReuseEnabled = false`, a deliberate temporary switch, so it never competes with the fast-path by `argmax faithfulness`). No reusable candidate ⇒ Empty. Every Empty node is summarized fresh in the faithfulness phase (a former-parent reuse would have avoided that LLM call).
_Avoid_: unsummarized node, placeholder.

**Component** (superseded):
Historical maintenance term for the connected region of lossy nodes rebuilt together under the loss-gated component rebuild (ADR-0021). Superseded by Affected Area / Dirty Level — there is no loss gate, no component floor, no forced grouping.
_Avoid_: use Affected Area.

**Endpoint** (superseded):
Historical term for leaf or healthy ≥2-child internal where the component traversal stopped (ADR-0021/0022). Superseded; endpoints are no longer a concept — the rebuild works over the whole level partition's members directly.
_Avoid_: use Dirty Level members.

**Dead Node** (superseded):
Historical term for an unreferenced node in the append-only arena after a P-as-root rebuild (ADR-0021). The incremental rebuild still leaves its superseded internal nodes unreferenced in the append-only arena (ids are never reused; unreachable orphans are skipped by every walk and dropped on the next save), but they are simply unreferenced nodes, not a maintained glossary concept.
_Avoid_: orphan, garbage node.

**Drain Loop**:
The TS orchestrator's run-until-empty loop: after each accepted mutation it coalesces a burst over a 500 ms quiescence window, then issues one atomic `maintenance_run` engine op (from a Bun Worker), which clears the whole mutation queue, runs one maintenance pass (per-level structural rebuild via `incremental_rebuild` — the fidelity DP runs inside it — → `re_summarize_faithfulness_pass` (the threshold/unknown gate is TEMPORARILY off by default — `MaintainOptions::faithfulness_gate_enabled = false`: only structurally incomplete nodes (empty summary text or unset `own_embedding`) are re-summarized, and `true` restores the gate) → single atomic `save_tree_with_hierarchy`), publishes the snapshot and returns; a mutation arriving mid-pass is never stranded — a successful pass re-runs immediately, a failed pass re-arms a fresh 500 ms window (no hot retry). `maintenance_run` is the sole writer, under the writer-only `mutation_mutex`; the interaction thread only enqueues. Because the pass is one engine call, a half-drained tree is never observable (ADR-0027).
_Avoid_: debouncer (a role description, not the term).

**Staleness Check**:
The cheap, LLM-free recovery guarantee of the event-driven workflow: on startup and periodically, a pass runs whenever `last_mutation_at > last_maintained_at`. Replaces the routine 5-minute maintenance pass as the only periodic component of maintenance. Specified but not yet wired: the per-mutation trigger is implemented, while the startup/periodic check requires the store to track timestamps and is deferred (ADR-0021 Decision 8, Open items).
_Avoid_: periodic pass, 5-minute timer.

### Embedding model

**Embedder**:
A frozen off-the-shelf sentence embedding model used for both node summaries and leaves. Vendor-agnostic and swappable via interface. (E1) was chosen for v0; the same model is used at build and query time. See ADR-0002 §4.
_Avoid_: text encoder, embedding API.

### Budget

**Context Budget**:
The maximum token count allowed in the final tree cover's combined context. The greedy heap expansion is bounded by this budget. (Originally specified in the user's first message.)
_Avoid_: context length limit, token cap.

**Parent-Summary Size Constraint** _(maintenance-time invariant, PART 1)_:
A parent summary's token size must never exceed the sum of its children's token sizes: `estimate_tokens(summary(P)) ≤ Σ_i estimate_tokens(child_i.text)`. Enforced at summarization time (initial build AND re-summarization) by the offset-aware summarizer. It makes the hierarchy budget-monotone — ascending to an ancestor never increases context cost — which is what guarantees that carrying a node (removing it from output when all its children are selected) is always a strict-or-equal saving. Enforced in `libs/maintain` (`summarize_draft.cpp`, the E4 output bound); recorded and relied upon in `tree_cover.hpp` and ADR-0002 §2 (amended by ADR-0017). A SOFT per-node output budget also exists as an opt-in/ship knob (`summary_token_cap`, ship default 100 via `kDefaultSummaryTokenCap`; ADR-0012 amendment): it ASKS the summarizer for ≤ cap tokens but never hard-truncates inputs — children's texts are always sent full, except when their total tokens exceed the LLM context window, in which case the inputs are hard-truncated to fit (ADR-0017) — so the _Avoid_ term below — "don't rely on a hard cap" — keeps its meaning.
_Avoid_: token cap on summaries.

**Query-Time Budget**:
The maximum wall-clock time for the query-time capability decision path. Currently set to ≤ 1000ms. Binds the choice of capability predictor (must not call the target LLM at query time; must be geometric / embedder-only).
_Avoid_: latency budget, response time.

### Target

**Target LLM**:
The cloud-API LLM that consumes the tree cover as context. Not invoked at query time (online invariant — see ADR-0002 §6); only used at maintenance time for summary generation and would-be-distillation probes (the latter abandoned for v0).
_Avoid_: generation model, downstream model, the model.

**Prompt**:
The incoming user query, embedded once at the start of a query. The embedding is L2-normalized for the capability score computation.
_Avoid_: query, question (question implies a narrower class than what the system actually serves).

### Protocol (MCP)

**MCP tool**:
One callable operation the server exposes to an MCP client (the Model Context Protocol's tool surface). The v0 tool surface is seven tools in the locked order: `retrieve(prompt, budget?) → context`; `trigger_maintain() → "maintenance requested" ack` (the "maintain" operation — enqueues a maintenance request onto the engine's queue, drained by the TS orchestrator's `maintenance_run`; ADR-0027); `insert(assertion) → "insert queued" ack` (no LLM needed — enqueues the insert); `build(assertions[]) → "build queued" ack` (requires the Target LLM — enqueues the build); `stats() → read-only tree summary`; then the two dev-facing tools `reset(archive_path?)`, an in-session store reset with an optional archive copy of the db, and `setr_switch(source_path, archive_path?)`, a hot-switch of the tracked database from another setr db file. The four acks are the engine enqueue ops' own result texts, mapped unchanged by the TS layer. The registry is STATIC — `kTools` in `apps/server/src/mcp/registry.ts` (the pin is now the frozen goldens in `apps/server/tests/mcp/registry.test.ts`; the C++ sources are deleted — verified byte-identical as of this audit; ADR-0026) — so no dynamic registration exists. A tool call whose arguments pass the dispatch schema checks but fail the handler's semantic checks (empty prompt, budget < 1) returns an `isError` tool result, not a protocol error.
_Avoid_: command, endpoint, plugin.

**JSON-RPC 2.0**:
The wire protocol of the MCP server (spec §5.1): requests/responses/notifications over a JSON object with `jsonrpc: "2.0"`, a `method`, optional `params`, and an `id` (absent ⇒ notification ⇒ no response). Error objects carry pinned standard message texts ("Parse error", "Invalid Request", "Method not found", "Invalid params", "Internal error") — never paraphrased. The dispatch layer validates `params` shape and `arguments` types against the registered `input_schema` (−32602); unknown extra properties are ignored; `minimum` ranges are advisory and enforced semantically by the handler.
_Avoid_: RPC, REST, WebSocket protocol.

**stdio transport**:
The MCP server's I/O channel: each JSON-RPC message is one newline-delimited line on stdin/stdout (CRLF tolerated, blank lines skipped, responses flushed per line). The transport is protocol-pure — the server library knows nothing about trees or LLMs.
_Avoid_: HTTP transport, TCP socket, pipes (the transport term is "stdio").

### Diagnostics

**setr-server**:
The merged diagnostics + MCP app (Bun + TypeScript, package `setr-server`; ADR-0026, amended) whose C++ compute engine is embedded in-process via `bun:ffi` (`apps/server/native/libsetr-engine.so`, extern-C `setr_engine_{create,call,destroy,free}`). Three role positionals share one CLI (`src/cli.ts`) and one read-only store path: the default run serves the 7-tool MCP surface over stdio (the explicit spelling is `mcp`; ADR-0026); `inspect` dumps tree shape, per-node properties, faithfulness, and health diagnostics from a SETree SQLite DB (never writes — a read-only pre-flight probe precedes the store open); `host` serves the same data as an interactive web UI over loopback HTTP (default port 8123; ADR-0016, amended) and hosts the chat. Chat mode (ADR-0025, amended) is a CLI REPL (`--chat`) and a web Chat tab driving the IN-PROCESS engine — the agent calls the MCP tools through a text-embedded protocol, manual tool runs join the agent-visible history, and the in-memory history is never persisted — but the chat is NOT read-only: mutation tools can change the store (the engine's db is always the app's `--db`). Every engine result crosses one serializer that dumps with nlohmann's `error_handler_t::replace`, so knowledge-base text that is not valid UTF-8 becomes U+FFFD on the wire instead of failing the call with an opaque internal error (valid UTF-8 is byte-identical); an unexpected engine failure carries its cause in the optional `text` field of the internal-error result.
