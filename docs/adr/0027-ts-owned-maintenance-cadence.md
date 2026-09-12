# ADR-0027: TS-Owned Maintenance Cadence over One Atomic `maintenance_run`

**Status:** Accepted — **supersedes:** ADR-0021 Decision 4 (the in-process C++ worker thread) and Consequences 4/5; ADR-0024 Decision 2 (the lock-free MPSC queue and its `wake_seq` wakeup machinery). **Amends:** ADR-0023 §6 (the sole writer is the engine's `maintenance_run`), ADR-0026 Decision 1/2 (the engine hosts no thread; the FFI host is two threads over one handle)
**Date:** 2026-09-12
**Source:** MAINTENANCE_WORKER_PLAN.md (the removal of the C++ maintenance worker), and `docs/REQUIREMENTS.md` §Server ("The server will do the orchestration of tasks and command the C++ engine, so the user will feel smooth interacting with the server") / §Build & Insertion & Maintenance

## Context

`apps/server/native/maintenance_worker.{hpp,cpp}` owned a C++ `std::thread`, a lock-free MPSC mutation queue, a 500 ms quiescence debounce, the writer-only `mutation_mutex`, and the published `shared_ptr<const Tree>` reader snapshot. It existed for one reason: `bun:ffi` calls are synchronous on the calling JS thread (ADR-0026 §2), so an LLM-bound maintenance pass cannot run on the Bun main thread without freezing the MCP loop and the web host. The apparatus paid for that with a thread, a lock-free queue, and wakeup machinery inside the engine — implementation the engine does not need to own, since the cadence is a control policy, not compute.

`REQUIREMENTS.md` splits the concern: the server orchestrates and commands the engine; maintenance must not stall interaction. The design that follows from that split is: the TS app owns **when** maintenance runs; the engine owns **how** and stays a compute library it commands.

## Decisions

### 1. The pass stays one atomic engine op — `maintenance_run`

The engine exposes one new op, `maintenance_run`: pop the whole mutation queue, apply each mutation with per-mutation isolation, run one maintenance pass when the gate fires, persist, publish the snapshot, and return a summary plus a `payload`. The op is the value-carrying core of the deleted `drain_once`; the coalescing loop is not part of it.

**Rejected: a per-level step protocol** (the obvious next question — `maintenance_*` step ops driving a resumable `SummarizeSession`). It buys **interruptibility** (bounded `setr_switch`/shutdown latency, observable progress), **not read latency**: reads were never the blocked party — they already bypass the writer path via the published snapshot (ADR-0024 Decision 3). It would cost two things: reads would have to move onto the pass thread (or mid-drain state — `Empty` nodes with `text=""`, levels committed but not yet drafted, stale fidelity — would have to be readable), and every engine op would have to carry resumable session state (a build arena, the oracle, a summarize session) across FFI calls. The only remaining stall — an admin `setr_switch` during a pass — is answered without a protocol (Decision 4).

### 2. Reads stay snapshot-served on the interaction thread

`retrieve` and `stats` load the published const snapshot with an atomic `shared_ptr` load and never touch the pass's state; the pass publishes at its end, from the pass thread, so a reader always sees a fully consistent tree and pays nothing. This is ADR-0024 Decision 3 unchanged, and it is why the pass's duration is irrelevant to read latency.

### 3. Two threads, one handle: a fixed division of ops

The FFI host is exactly two threads over one `EngineHandle`:

- the **interaction thread** (the Bun main thread) — `retrieve`, `stats`, the four mutating ops' guard/enqueue paths, and `setr_switch`. Every call is short and none waits for the pass.
- the **pass thread** (a Bun Worker, `apps/server/src/engine/worker.ts`) — `maintenance_run` only, at most one at a time, serialized by the writer-only `mutation_mutex`.

The division is the contract; the old blanket "single caller" rule no longer applies. Engine ownership (`setr_engine_create` / `setr_engine_destroy`) stays on the interaction thread — the worker borrows the handle and must not create or destroy it.

### 4. Non-blocking switch

`setr_switch` acquires the writer-only mutex with `try_lock`, not a blocking `lock_guard`. If a pass holds it — or the queue is non-empty — the call returns the pinned `setr_switch: worker busy, retry later` isError immediately rather than blocking the client for the pass's duration; the client retries. No step protocol is needed for this.

### 5. The maintenance LLM's HTTP client stays in C++

The cadence moves to TS; the model call does not. The LLM client (`OpenAiCompatibleLlm`) and the two-call draft protocol stay engine-internal so `apps/benchmark --llm-base-url` and the engine share one wire implementation. Orchestration means cadence and control policy — when to drain, coalescing, error reporting — while issuing the maintenance request stays compute. The stricter reading of §Server (the app issues every LLM call) is a different decision; it would move the draft protocol to TS.

## Consequences

- **The engine hosts no thread.** `maintenance_worker.{hpp,cpp}` and the `setr_engine_worker_test` target are deleted (ctest 20 → 19); the queue, the pending-maintenance flag, the in-memory oracle, and the pass counters live in a passive `MaintenanceState` (`apps/server/native/maintenance_state.hpp`).
- **The 500 ms quiescence debounce lives in TS** (`apps/server/src/engine/drain.ts`), pure over an injected `runPass`, and the driver renders the run's two payload channels (`payload.failures` as `setr-server: warning: <line>`, `payload.messages` as `setr-server: <line>`). A pass that **succeeded** re-runs immediately when a mutation arrived while it was in flight — that mutation was enqueued after the run popped its queue, so without the immediate re-run it would wait for the next interaction. A **failed** pass stops the loop with no hot retry, but the mutation noted during it is not stranded: it re-arms a **fresh quiescence window**, because the mutation is already accepted and sitting in the engine's queue. That is the deleted C++ run loop's queue-driven re-entry (it re-evaluated its queue regardless of the previous drain's outcome) with the engine no longer re-entering by itself — Decision 1's split, where the op is "one atomic engine op" and "the coalescing loop is not part of it".
- **Cost accepted:** `setr_switch` refuses while a pass runs instead of waiting (the client retries), and `close()` **does** outlive an in-flight pass — deliberately: the worker's dispatch is synchronous, so its `stop` reply is posted only after a running `maintenance_run` returns, and `close()` awaits that reply before `worker.terminate()` and `setrEngineDestroy` (order: stop ack → terminate → destroy). The handle is borrowed by the worker, so destroying the engine under a running call would be a use-after-free; the cost is shutdown latency bounded by the remaining pass (itself bounded by the engine's LLM timeout), not a free kill. The old `worker->stop()` was *not* the cheaper option ADR-0027's own plan assumed: `MaintenanceWorker::stop()` exchanged the stop flag, dropped the still-queued mutations with a log line, then `worker_.join()`ed — so it too blocked for the whole in-flight drain, and it additionally discarded queued work. MAINTENANCE_WORKER_PLAN.md's "shutdown does not join a running pass" is accordingly superseded by this safe ordering.
- **`REQUIREMENTS.md` clauses met:** insertion acks are O(1) queue pushes on the interaction thread; no interaction call takes the writer lock; reads never queue behind the pass; the pass runs off the interaction path. "Always trigger the maintenance" holds only when a TargetLLM is configured — with none, the mutation still applies but the pass is skipped (parity with the deleted gate), which is unimplementable rather than unimplemented on an LLM-less deployment.
- **Staleness check (ADR-0021 Decision 8) stays deferred.** The drain is still driven per mutation, and this change adds no store timestamps.

## Considered Options

- **Per-level step ops with a resumable session** — rejected: buys interruptibility, not read latency, at the cost of resumable state across FFI calls (Decision 1).
- **Call `maintenance_run` on the interaction thread** (no Bun Worker) — rejected: correct but stalls the interaction path for the pass's duration, which the snapshot cannot protect against if reads share that thread. Kept as the contingency if `bun:ffi` in a Worker ever breaks.
- **Move the LLM client to TS** — rejected: forks the wire implementation and the draft protocol (Decision 5).

## References

- ADR-0021 Decision 4 / Consequences 4–5 — the in-process worker thread this supersedes (amended in place).
- ADR-0023 §6 — the two-phase drain; the sole writer is now the engine's `maintenance_run`, order unchanged.
- ADR-0024 Decision 3 — the published snapshot this leans on; Decision 2's queue is retired here.
- ADR-0026 Decision 1/2 — the FFI host (two threads, one handle), the bounded-stall contract, and the `payload` result field.
- `apps/server/src/engine/{worker,drain,client,config,protocol}.ts`, `apps/server/native/{maintenance_state.hpp,engine_ops.cpp,engine_api.cpp}`.
