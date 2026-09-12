# ADR-0024: Lock-Free Readers, Lock-Free MPSC Mutation Queue, Leaf-Root Wrap, and Worker-Side Reset Archive

**Status:** Accepted — amended 2026-09-12 (Decision 2's Treiber MPSC queue and `wake_seq` wakeup machinery are removed — now a mutex-guarded `std::deque`; the snapshot and the leaf-root wrap stand — ADR-0027)
**Date:** 2026-09-01
**Source:** The e2e real-case round through the merged server — `setr_stats`/`setr_retrieve` stalling behind the worker's drain

The sole writer of the in-memory `core::Tree` — the maintenance worker at this ADR's time, the engine's `maintenance_run` since ADR-0027 — holds one lock for its ENTIRE drain (mutations + LLM maintenance pass); previously every tool handler (readers included) took that same `tree_mutex`, so `setr_retrieve`/`setr_stats` could block for minutes behind a pass. We replace the reader-side locking with a published const-tree snapshot served lock-free, replace the writer's queue with a lock-free MPSC queue, replace insert's leaf-root refusal with an automatic wrap, and move reset's db-dependent guards + archive copy to the writer side. Of these, the lock-free MPSC queue and its `std::atomic::wait` wakeups are since removed — the queue is a mutex-guarded `std::deque` in the engine's passive `MaintenanceState`, and the drain runs as the engine's `maintenance_run` on the orchestrator's Bun Worker (ADR-0027).

## Context

ADR-0021/0023 established the sole-writer worker (the engine's `maintenance_run` since ADR-0027): the server thread enqueues mutations and the writer drains them (structural rebuild + faithfulness resummarization) while holding the writer-only mutex for the whole drain. The tool handlers (retrieve, stats, build's empty-tree guard, insert's leaf-root guard) locked the same mutex around their reads. A pass can take minutes (LLM-bound), so a reader blocked on the mutex stalls the whole MCP surface. The e2e flow (real LLM) surfaced this: `setr_stats` after a build/insert could hang until the pass finished.

## Decisions

### 1. Leaf-root wrap instead of refusal (insert_leaf)

A legacy single-leaf-build tree (a leaf root) used to be refused: `insert_leaf` threw `std::logic_error("insert_leaf: non-empty tree root is a leaf; ...")`, and the insert handler pre-checked it with a friendly isError. Now `insert_leaf` WRAPS a leaf root in a fresh internal frame instead: the frame copies the leaf's `text` and `own_embedding` verbatim (the arena is a flat `std::vector` — copied BEFORE `add_node` invalidates references), gets `subtree_depth = 1`, holds the old root as its single child, becomes the new root, and `compute_fidelity_loss` runs immediately so the frame is DP-ready for the placement path's `require_ancestor_ready`. The frame is the same citizen as a wrapper (ADR-0023): fidelity 0 → faithfulness 100, zero LLM work, depths set at creation. The handler-side leaf-root guard in `setr_insert` is deleted — insert never takes the writer lock; the wrap happens in `insert_leaf` at apply time (ADR-0027).

_Rationale:_ the refusal was a dead end (a client could never grow the tree); wrapping reuses the existing wrapper citizen so no new invariant or code path appears, and it removes the last lock-taking branch from the insert handler.

### 2. Lock-free MPSC mutation queue (worker)

`std::deque<Mutation>` + `mutex_` is replaced by an intrusive singly-linked list with an `std::atomic` head (Treiber-stack shape): enqueue = allocate a node + CAS push (never blocks, no locks held); drain = CAS-pop the whole list and reverse it into FIFO order (pushes build LIFO). Control flags become atomics (`maintenance_requested_`, `draining_`, `stop_`); `is_idle()` keeps its semantics (queue empty && !draining_ && !maintenance_requested_). The 500 ms quiescence debounce, the FIFO mutation order, `stop()` dropping queued mutations with the existing log message, and `request_maintain()` flag+notify are all preserved.

Wakeups use `std::atomic::wait`/`notify` on a monotonic generation counter (`wake_seq_`) instead of a condition_variable: a plain CV with a lock-free producer cannot guarantee the notify is not lost between the waiter's predicate check and its block (the classic lost-wakeup; the old code was safe only because the push held `mutex_`). `std::atomic::wait` combines the value check with the block, so a push + notify can never be lost. The debounce window (which needs a timeout, which `std::atomic::wait` lacks) is polled at a 10 ms granularity; `stop()` latency inside the window is bounded by that interval.

_Rationale:_ the enqueue path is on the MCP hot path (one call per tool RPC); a lock-free queue makes producers wait-free and removes any chance of a producer blocking behind the worker's wait/unblock transitions. No new dependencies (C++20 standard facilities only).

### 3. Published tree snapshot; readers become lock-free

New shared state: `std::atomic<std::shared_ptr<const setr::core::Tree>>`, initialized to an empty-tree snapshot and owned by the engine handle (wired from the server boot into the write path and the reader ops). The writer republishes at the END of every drain — AFTER the maintenance pass and persistence — including after reset (an empty tree), after build (the built tree), when the pass threw (structural changes still applied), and when a drain ran only maintenance. `setr_switch` republishes after its swap (it is the one writer-side mutation that runs outside the drain). Readers (`retrieve`, `stats`, build's empty-tree guard) atomic-load the snapshot and run against the const copy — never blocking on a mid-drain tree. There is no bypassing seam: every production op serves or updates the published snapshot (ADR-0027).

`mutation_mutex` (renamed from `tree_mutex_`) remains ONLY for writer-side exclusion: the writer's drain (the engine's `maintenance_run`, on the orchestrator's Bun Worker since ADR-0027) and the `setr_switch` handler — the only two holders. All "readers lock for consistency / fresh medians" comments are removed — retrieve takes a `const Calibration` and no median is updated anywhere.

_Rationale:_ the snapshot gives readers a consistent, immutable view at O(1) publish cost (a shared_ptr copy — the tree itself is copied into the snapshot once per drain, which is cheap relative to the pass). The writer's drain stays the sole writer of the live tree.

### 4. Reset archive moved to the writer side

The reset handler previously ran the read-only guard, the WAL journal-mode guard, and the archive copy synchronously (under `tree_mutex_`), then enqueued the destructive sequence. Now the handler performs only FILESYSTEM-SAFE argument checks (blank `archive_path`, canonical self/sidecar equality, destination-exists no-clobber) and enqueues a `ResetMutation` carrying the optional archive path; the WRITER's drain (the engine's `maintenance_run` since ADR-0027) runs the full guard set (read-only store, WAL journal-mode PRAGMA — db access must happen inside the drain, never on the handler thread while the writer owns the connection), the archive copy, and the destructive sequence. On any refusal or copy failure the run aborts that reset mutation, and the message travels in the run's `payload.failures` (the TS orchestrator warns it on stderr — ADR-0027). There is no synchronous bypass seam: the db-dependent guards and the archive run inside the drain. The reset tool doc comment states that db-dependent rejections surface asynchronously (in the run's `payload.failures`) and the client ack is "reset queued".

The shared archive guard helpers (`validate_archive_destination`, `archive_current_db`, `require_read_write_store`, `is_blank`) move to a single app-side header (`archive_helpers.hpp`) used by both the reset/switch handlers and the drain's reset apply step — no duplication.

## Consequences

- `setr_retrieve`/`setr_stats`/`setr_build` never block behind a maintenance pass; the writer's drain (`maintenance_run`, on the orchestrator's Bun Worker — ADR-0027) is the only long critical section and it excludes only writers.
- `setr_insert` takes only the queue mutex (an O(1) push) and never the writer lock; a legacy leaf-root tree grows by wrapping (in `insert_leaf`, at apply time).
- Reset db-dependent rejections are asynchronous: a client sees "reset queued" for a read-only or WAL-mode store; the refusal travels in the run's `payload.failures` and the TS orchestrator warns it on stderr (ADR-0027).
- `setr_switch` still runs fully handler-side (the interaction thread): it `try_lock`s the writer-only mutex and refuses with the pinned busy text unless the queue is drained, and it republishes the snapshot so readers immediately see the switched tree.
- The queue is a plain `std::mutex`-guarded `std::deque` in the engine's passive `MaintenanceState`, and the pending-maintenance flag and pass counters live beside it; the lock-free MPSC queue with its `std::atomic::wait` wakeups — and the `stop()`/destructor reclamation it needed — are removed with the worker (ADR-0027).

## Considered Options

- **Keep a condition_variable for wakeups with lock-free producers** — rejected: a notify can land between the waiter's predicate check and its block (lost wakeup) unless the producer holds the CV mutex, which would make enqueue blocking. `std::atomic::wait` has no such gap.
- **Reader lock-free via seqlock / RCU-style epoch** — rejected: overkill and not portable without dependencies; the atomic shared_ptr snapshot is C++20-native, boring, and matches the "readers never wait" goal.
- **Keep the reset archive in the handler** — rejected: the archive copy reads the live db file the writer owns; running it on the handler thread races the writer's connection. Moving it to the writer side (which already holds the writer mutex during the drain) makes the copy atomic w.r.t. the sole writer.

## References

- ADR-0021/0023 — sole-writer worker, drain protocol, wrapper citizen, depths-at-creation (the leaf-root wrap reuses the same conventions). This ADR supersedes ADR-0021's "Reset archive placement" app-wiring paragraph (the archive now runs on the writer side — the engine's `maintenance_run` since ADR-0027 — not the handler).
- ADR-0007 — apps are wiring points; the snapshot and archive helpers live app-side.
- `apps/mcp-server/maintenance_worker.{hpp,cpp}`, `apps/mcp-server/mcp_server_tools.{hpp,cpp}`, `apps/mcp-server/main.cpp`, `libs/maintain/src/insert_leaf.cpp`.

## Amendment 2026-09-10 — path map (ADR-0026 merge)

The app-side files this ADR names moved with the merge:

| Cited path | Current path |
| --- | --- |
| `apps/mcp-server/maintenance_worker.{hpp,cpp}` | `apps/server/native/maintenance_worker.{hpp,cpp}` |
| `apps/mcp-server/mcp_server_tools.{hpp,cpp}` | `apps/server/native/engine_ops.{hpp,cpp}` (the same seven handlers as free functions) |
| `apps/mcp-server/main.cpp` | `apps/server/native/engine_api.cpp` (snapshot ownership + the worker wiring) |
| `apps/mcp-server/archive_helpers.hpp` | `apps/server/native/archive_helpers.hpp` |

The decisions are unaffected: the published `std::atomic<std::shared_ptr<const Tree>>` snapshot, the lock-free MPSC queue with `std::atomic::wait` wakeups, the leaf-root wrap in `insert_leaf`, and the worker-side reset archive all ship as recorded. `libs/maintain/src/insert_leaf.cpp` is untouched by the merge.

## Amendment 2026-09-12 — the MPSC queue and its wakeup machinery are removed; the snapshot and the wrap stand

Decision 2's Treiber MPSC mutation queue and its `wake_seq` (`std::atomic::wait`/`notify`) wakeup machinery are **removed** from the engine: the queue is now a plain `std::mutex`-guarded `std::deque` in the engine's passive `MaintenanceState`, and the 500 ms coalescing debounce lives in the TS orchestrator (ADR-0027). The 2026-09-10 path-map amendment's closing sentence — that the lock-free MPSC queue with `std::atomic::wait` wakeups "ships as recorded" — no longer holds, and its first table row now points at a deleted file (`apps/server/native/maintenance_worker.{hpp,cpp}`); that row's subject is gone, not relocated.

Decision 3's published snapshot **stands and is load-bearing** exactly as recorded: it is what makes the interaction path independent of the pass. The republish now happens at the end of the engine's `maintenance_run` (invoked from the orchestrator's Bun Worker, ADR-0027) instead of `drain_once`; the initial empty-then-loaded publish and `setr_switch`'s republish are unchanged.

`mutation_mutex` remains the writer-only lock and is now `try_lock`ed by `setr_switch`, which yields the pinned busy refusal instead of blocking for a pass's duration. Decision 1's leaf-root wrap in `insert_leaf` is untouched, and Decision 4's placement of the reset archive on the writer side is unchanged — its executor is now `maintenance_run`.
