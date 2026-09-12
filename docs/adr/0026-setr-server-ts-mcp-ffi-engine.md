# ADR-0026: Merge MCP server into apps/server — TS MCP layer + FFI-embedded C++ engine

**Status:** Accepted — amended 2026-09-10 (default role is the stdio MCP server; the inspector moved behind `inspect`); amended 2026-09-12 (the FFI host is two threads over one handle — `maintenance_run` on a Bun Worker; the call result gains `payload` — ADR-0027)
**Date:** 2026-09-09
**Source:** SETR_SERVER_MERGE_PLAN.md (the phase-by-phase record of this change), the C++ sources it replaced (apps/mcp-server, libs/mcp, apps/inspect), and the bun tests that mirror them (apps/server/tests/mcp/).

## Context

The repo shipped three consumer surfaces with overlapping roles: the C++ stdio MCP server (`apps/mcp-server`, `setr-mcp-server`), the Bun diagnostics app (`apps/inspect`, `setr-inspect` — one-shot dumps, loopback web host, chat that SPAWNED the C++ binary), and `libs/mcp` (the C++ protocol library). The chat's spawn contract (config `mcp.command`/`mcp.args`, a child process per session, `--db` accepted-and-ignored) was a standing wart, and the protocol lived twice (C++ server, TS client).

Decision: merge everything into ONE Bun app `apps/server` (package `setr-server`) with role positionals — default = one-shot dump, `host` = loopback web UI + chat, `mcp` = stdio MCP server — and embed the C++ compute engine in-process via `bun:ffi` as a shared lib under `apps/server/native/`. `libs/mcp` and the C++ `apps/mcp-server` binary are deleted; the C++ protocol suite is replaced by bun tests mirroring it 1:1; the engine-semantics C++ suites retarget onto the engine lib (`tests/engine`: `setr_engine_{ops,worker,config}_test`). ctest goes 20 → 19 targets (back to 20 on 2026-09-10 with the added `setr_engine_api_test`).

## Decisions

### 1. Topology: one TS app + one C++ engine shared lib

`apps/server/src/` owns CLI parsing, the one-shot inspector, the web host, chat (config/agent/REPL), the MCP protocol, the static tool registry, and the engine adapter (`src/mcp/{protocol,registry,types,engine}.ts`). `apps/server/native/` is a CMake SHARED target `setr_engine` (`OUTPUT_NAME setr-engine` → `build[/-release]/apps/server/native/libsetr-engine.so`) carrying the former mcp-server wiring (config seam, engine ops, passive maintenance state) behind a narrow extern-C API:

```c
extern "C" {
char* setr_engine_create(const char* config_json);   // malloc'd JSON; free via setr_engine_free
char* setr_engine_call(void* handle, const char* op, const char* args_json);
void  setr_engine_destroy(void* handle);
void  setr_engine_free(void* p);
}
```

`setr_engine_create` receives `{"config_file": "<path>"|"", "overrides": {...}}` and replicates the deleted binary's boot order; overrides are validated TS-side (grammar/bounds mirror the C++ CLI parse rules). Create results carry `warnings`; call results are `{ok, content, isError}` or `{ok:false, kind: "handler"|"internal"}` (handler = the C++ allowlist → isError tool result, always carrying `text`; internal → -32603). An unexpected internal failure adds the optional `text` field with its cause (`engine_api.cpp:99`, used at `:533`), so the client sees a diagnosable `-32603` instead of a bare kind; a bad handle/op/args yields the text-less internal shape. N-API was rejected: it would need vendored Node headers (repo rule: no new dependencies); `bun:ffi` is a Bun builtin.

### 2. FFI sync calls: bounded stalls accepted

`bun:ffi` calls are synchronous on the JS thread. Every engine op is bounded by design (enqueue acks µs; `retrieve` hard cap 1000 ms; `stats` ms; `setr_switch` copies the db — seconds for huge dbs), so the event-loop stall is ≤ that bound — accepted and documented. Contingency if `bun:ffi` breaks or the stall proves unacceptable: switch the SAME extern-C API behind a small N-API addon — no other design change. (Implementation notes: Bun converts pointer args from JS numbers only — strings must be passed as null-terminated buffers, handles as numbers; the char* returns are cloned via `CString` and freed immediately.)

### 3. The MCP protocol moves to TS; wire bytes stay byte-identical

`src/mcp/protocol.ts` is a faithful port of the deleted `libs/mcp/src/mcp_server.cpp`: identical guard-chain order, pinned messages (`Parse error`/`Invalid Request`/`Method not found`/`Invalid params`/`Internal error`), single-owner `validateArguments` (object-ness, required presence, property types; NO range checks — `minimum` is advisory; unknown extras ignored), and the exception mapping (allowlisted runner errors → isError tool results; everything else via `ToolCallError` codes). `handleLine` is async (the runner is async). The chat adapter dispatches through the SAME `runTool`/`validateArguments` — no duplicated validation.

**Wire-bytes correction (the plan's original templates were wrong):** nlohmann's default object storage is `std::map`, so the real C++ binary serializes every JSON object with keys SORTED lexicographically at every level — error lines are `{"error":…,"id":…,"jsonrpc":"2.0"}`, result lines `{"id":…,"jsonrpc":"2.0","result":…}`, tool objects `{description, inputSchema, name}`, and content blocks `{text, type}`. The TS port serializes canonically (sorted keys) and its byte-goldens were generated by COMPILING the real C++ schema initializer lists through nlohmann (the bun registry test pins each of the seven schemas' canonical text). The static registry `kTools` in `src/mcp/registry.ts` copies the seven tools' literals byte-for-byte from the C++ sources before their deletion; the C++ `register_*_tools` seams and duplicate-registration protection are gone — no dynamic registration exists.

### 4. Engine boot timing: lazy in chat, eager in the mcp role

The old client spawned the server on first tools use. Now: `start()` dlopens only (idempotent, single-flight); the engine CREATE happens lazily inside the first tool CALL — `/tools` and the web status list the registry without booting the engine (`connected` = engine created). The `mcp` role deviates deliberately: it creates the engine EAGERLY at boot (fail-fast parity with the deleted binary — create failure is `setr-server: fatal: <detail>` + exit 1, warnings print to stderr as `setr-server: warning: <w>`). The mcp role branch landed with Phase 5 so the advertised positional is never mis-routed. Close always destroys the engine (the db is current between engine runs); `close()` awaits the worker's `stop` reply — which the synchronous dispatch posts only after an in-flight `maintenance_run` returns — before terminating the Bun Worker and destroying the handle (ADR-0027).

### 5. Config and env renames; the chat config's `mcp` key now carries engine fields

`SETR_INSPECT_CONFIG` → `SETR_SERVER_CONFIG`; `SETR_INSPECT_LLM_API_KEY` → `SETR_SERVER_LLM_API_KEY`; default chat config path → `apps/server/chat.config.json`. The chat config FILE keeps its two keys `chat` and `mcp`, but `mcp.*` is now the engine's option fields (all optional): `model`, `vocab`, `llm_base_url`, `llm_model`, `llm_timeout_s`, `beta`, `tau`, `default_budget`, `max_concurrency`, `context_window` — bounds mirror the C++ CLI parse rules. The spawn keys `mcp.command`/`mcp.args`/`mcp.init_timeout_s` are RETIRED and fail the load as unknown keys (strict-schema loudness unchanged). Completeness is now `chat.base_url` only. The engine db is always the app's `--db` — the old "chat accepts-and-ignores `--db`" wart is gone. Precedence: app CLI > chat-config `mcp.*` > `SETR_CONFIG`/`--config` file > built-in defaults (`llm_api_key` only from `--llm-api-key`; `SETR_LLM_API_KEY` is read engine-side).

### 6. In-process chat client seam

`ChatSessionDeps.client` widened to a structural `ChatClient` interface in `src/mcp/types.ts` (`start`/`connected`/`listTools`/`callTool`/`updateEngineConfig`/`close`) so fakes inject without casts. `EngineClient` implements it; its `engineRunner` member is the `ToolRunner` face for the protocol server — `ChatClient.callTool` returns `McpCallResult {content, isError}` while `ToolRunner.callTool` returns `ToolResult {text, isError}`, and one method cannot satisfy both return types, so the two faces are separate members of one object. Tool errors surface in chat exactly like the old spawned-client texts (`mcp: tool call failed: Method not found` / `Invalid params` / `Internal error`); load failure is `mcp: cannot load engine library (tried: <paths>): <detail>`; create failure is `mcp: engine failed to start: <detail>`.

### 7. JSON-parsing divergences from nlohmann (recorded, accepted)

- `JSON.parse` loses the int-vs-float lexical distinction: `100.0` passes the integer check here while nlohmann rejected it (both untestable-in-practice for real budgets).
- Numbers beyond 2^53 lose precision (engine ops read them as doubles anyway).
- `--beta`/`--tau` reject hex floats (`0x10`) that C's `strtof` would accept — the value rides JSON to the engine, where only decimal doubles exist.
- `--llm-timeout`'s cap `LONG_MAX/1000` (9223372036854775) is not representable as a double: the CLI boundary uses an exact bigint (matches C++ exactly); the config-file validator compares against the nearest double (…776) while its error message pins the exact C++ cap — an off-by-one only at the very top of the range.
- `serveStdio` flushes a final unterminated line at EOF (readLines behavior), which the C++ `getline` transport dropped.

### 8. Engine lib loading: trees, env, sanitizers

The loader tries `build-release/apps/server/native/libsetr-engine.<suffix>` FIRST then `build/…` (the Release tree is the default because a Debug-tree lib is unusable under bun — amended 2026-09-09; repo root is four dirs up from `src/engine/`); `SETR_ENGINE_LIB` (non-empty) wins. **Bun runs use the Release-tree lib.** Debug-tree libs are ASan/UBSan-instrumented and are NOT supported under bun: dlopening one without the sanitizer runtimes preloaded aborts the process, and on this toolchain even with `LD_PRELOAD` the instrumented lib crashed at a C++ exception boundary inside the engine (empty-store load path) — the Debug tree remains the ctest/unit-test tree, where the sanitizers run natively. Maintenance diagnostics ride the run's `payload.failures` and are warned on the app's stderr (no capture); the run's `payload.messages` progress lines print as plain `setr-server: <line>`. `scripts/locomo/run_locomo.py` (a pure stdio JSON-RPC client) now spawns `bun apps/server/src/index.ts … mcp`.

## Consequences

1. **One process, one db path.** Chat and the mcp role mutate the same store the inspector reads, through the engine; no child process, no spawn contract, no `--db` wart. The 7-tool surface and the wire semantics are unchanged for clients (a client cannot tell the server was reimplemented — byte-identical responses).
2. **Protocol coverage moved to bun tests.** `tests/mcp/protocol_test.cpp` was deleted with `libs/mcp`; its groups are mirrored 1:1 in `apps/server/tests/mcp/protocol.test.ts` (identical request strings; a subset additionally pins full wire bytes), and the registry is pinned byte-for-byte by `tests/mcp/registry.test.ts`. `tests/engine/` carries the C++ engine-semantics suites (`setr_engine_{ops,config}_test`) plus the C-ABI suite `setr_engine_api_test`; the merge itself took ctest from 20 to 19 targets, the API suite (added 2026-09-10) restored 20, and deleting `setr_engine_worker_test` with the worker (ADR-0027) returns the total to 19.
3. **bun test never dlopens the engine lib.** The loader is an injected seam; the adapter level (`EngineLibSymbols`) returns plain strings, so the engine adapter's pure logic (config precedence, result mapping, error texts) is unit-tested with fakes. Real-lib verification is end-to-end (mcp-role wire check, chat REPL) with the lib guaranteed present.
4. **Chat enablement shrank to `chat.base_url`.** The interactive setup editor and the web settings form no longer ask for a server command — the engine fields are optional (leave empty → CLI flags/defaults).
5. **Docs and names.** AGENTS.md/CONTEXT.md/architecture.md/README.md and the e2e workflow describe the merged app; ADR-0016 and ADR-0025 are amended in place (this record supersedes their spawn-era mechanics, not their contracts).

Cross-refs: ADR-0025 (chat semantics; amended for the in-process engine), ADR-0016 (web host; renamed into apps/server), ADR-0007 (apps are wiring points — now the TS app + the engine lib), ADR-0024 (the published snapshot / lock-free readers), ADR-0027 (TS-owned maintenance cadence; the two-thread FFI host), ADR-0023 (incremental rebuild unchanged, engine-side).

## Amendment 2026-09-10 — default role is the stdio MCP server; the inspector moves behind `inspect`

The role contract changed. With **no role positional** the app now serves the **stdio MCP server** — Decision 4's `mcp` behavior unchanged: MCP 2025-06-18 newline-delimited JSON-RPC over stdio, the seven tools in locked order (`retrieve`, `trigger_maintain`, `insert`, `build`, `stats`, `reset`, `setr_switch`), the engine created EAGERLY at boot (create failure `setr-server: fatal: <detail>` + exit 1, warnings on stderr as `setr-server: warning: <w>`), EOF ends the server with exit 0. The one-shot DB inspector moved behind a new **`inspect`** positional (the former default: plain tree dump, `--node`, `--flat`, `--json`, `--full-vectors`, `--top-loss`/`--top-fidelity`/`--top-faithfulness`, `--truncate`). The formatting flags are valid ONLY in `inspect` mode — given without the positional they are a usage error (`option <flag> requires inspect mode`). The explicit `mcp` positional remains accepted as the explicit spelling of the default role (no behavior change), so existing `... mcp` invocations keep working; `host` (`--port`/`--open`/`--no-open` host-only), `--chat [path]` (now exclusive with `inspect` and with `mcp`), the engine options, and `--db` in every role are unchanged.

Rationale: the merged app's primary consumer path is MCP clients, so the agent-facing surface should not require a positional, while the inspector is a diagnostic and can carry one. The Context's "default = one-shot dump" role list and Decision 4's "the `mcp` role" naming describe the pre-amendment contract and stay historical; this amendment records the change.

## Clarification 2026-09-10 — where the retired pieces live now

The `Source:` and Context sections above name `apps/mcp-server`, `apps/inspect` and `libs/mcp` as the replaced sources — correct historically, but those paths no longer exist. Post-merge locations:

| Retired | Current home |
| --- | --- |
| `apps/mcp-server` (C++ binary) | deleted; its wiring is `apps/server/native/` (`engine_api.{hpp,cpp}` boot, `engine_ops.{hpp,cpp}` handlers, `maintenance_state.hpp` — the passive queue/oracle state behind `maintenance_run`, `config.{hpp,cpp}`, `archive_helpers.hpp`), its CLI grammar `apps/server/src/cli.ts` |
| `libs/mcp` (C++ protocol library) | deleted; ported to `apps/server/src/mcp/protocol.ts` + `registry.ts` |
| `apps/inspect` (Bun diagnostics app) | deleted; merged into `apps/server/` (`src/index.ts` roles, `src/host.ts`, `src/inspect.ts`, `src/chat/`, `public/`) |

`tests/engine/` hosts the retargeted C++ engine-semantics suites (`setr_engine_{ops,config}_test` + the C-ABI `setr_engine_api_test`; `setr_engine_worker_test` was deleted with the worker — ADR-0027) and the Bun suite in `apps/server/tests/` mirrors the deleted C++ protocol tests 1:1.

## Amendment 2026-09-12 — the FFI host is two threads; `maintenance_run` runs on a Bun Worker

Decision 1's engine no longer hosts a thread: `maintenance_worker.{hpp,cpp}` is deleted and its drain loop becomes the single `maintenance_run` op, driven by the TS orchestrator (ADR-0027). The engine adapter also leaves `src/mcp/`: it is now `apps/server/src/engine/{client,worker,drain,config,protocol}.ts` (the protocol/registry half stays in `src/mcp/`).

Decision 2's bounded-stall contract holds unchanged for the interaction ops, but the pass is deliberately NOT on the interaction thread — it would be the one unbounded call. The FFI host is **two threads over ONE handle**:

- the **interaction thread** (the Bun main thread) runs `retrieve`, `stats`, the four mutating ops' guard/enqueue paths, and `setr_switch`;
- a **Bun Worker** (`apps/server/src/engine/worker.ts`) runs `maintenance_run` only, at most one at a time, serialized by the engine's writer-only `mutation_mutex`.

Ownership stays on the interaction thread (`setr_engine_create`/`setr_engine_destroy`); the worker borrows the handle. A successful call result gains a **`payload`** field: `{ok: true, content, isError, payload}` — always an object on the wire (`{}` where an op has nothing to report). `maintenance_run`'s payload carries `applied` (`{insert, build, reset}`), `mutated`, `maintain`, `pass`, and **two string arrays**: `messages` — the progress/success lines the deleted worker used to print ("inserted: id=… affected_path=[…]", "build complete: …", "reset complete: …") — and `failures` — the diagnostic lines ("maintenance: insert failed: …", "maintenance: reset failed: …", "maintenance: build failed: …", "maintenance pass failed: …"). The TS driver renders the two channels differently: `failures` as `setr-server: warning: <line>`, `messages` as `setr-server: <line>`, so a successful mutation is never dressed as a warning (the dead `"maintenance worker: "` prefix is gone either way). This two-channel split supersedes MAINTENANCE_WORKER_PLAN.md's single-`payload.messages` clause; the remaining keys are as planned.

Two Context-section figures above are merge-time history: the suite list `setr_engine_{ops,worker,config}_test` and the ctest 19 → 20 target count. After this change the engine suites are `setr_engine_{ops,config}_test` plus `setr_engine_api_test`, and ctest totals 19.
