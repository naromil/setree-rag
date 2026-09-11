# ADR-0016: Web Inspect Host — Loopback HTTP UI for setr-inspect

**Status:** Accepted — amended 2026-09-06 (Bun+TypeScript cutover; see Amendment at the end)
**Date:** 2026-08-15
**Source:** Implementation records — the original C++ host (apps/inspect/host.{hpp,cpp}, web_page.hpp, main.cpp; verified by tests/inspect/host_test.cpp) was removed in the 2026-09-06 cutover; the current implementation is the Bun+TypeScript port in apps/inspect (src/host.ts, src/serve.ts, public/index.html + app.js + styles.css).

## Context

setr-inspect is the read-only diagnostics app: it loads a SETree SQLite DB through a read-only pre-flight probe and dumps tree shape, per-node properties, calibration baselines, and health warnings through text formatters. The CLI is one-shot and text-oriented — fine for scripting, awkward for actually reading a tree. A tree has a natural visual shape (root, internal nodes, leaves), and the inspection data already exists in structured form (`Inspection` + `format_json`), so an interactive view is a presentation problem, not a data problem.

An interactive view needs an HTTP server, which collides with the repo's dependency rule: everything arrives via pkg-config, nothing is vendored, and new third-party dependencies are not added lightly. The app's socket needs are modest — serve one page and a small JSON API to a browser on the same machine. A full HTTP library would be the first extra dependency in the app layer.

The security posture is likewise modest: setr-inspect is a local diagnostics tool. Loopback-only binding (127.0.0.1), no TLS, no auth — acceptable because the server never leaves the machine and never writes.

Two constraints shape the serving model. First, the DB is not necessarily quiescent: a maintenance server or the MCP server may rewrite the store while the page is open, so the UI needs an explicit reload path that re-reads the DB. Second, embeddings are large and trees can be deep, so full vectors must be opt-in per node and the Tree tab must lazy-load children on demand.

## Decisions

### 1. The `host` subcommand — a hand-rolled loopback HTTP server, zero new dependencies

`setr-inspect --db <path> host` binds 127.0.0.1 (default port 8123; `--port <n>` overrides, `0` = ephemeral with the real bound port printed at boot; `--no-open` disables the xdg-open auto-open). The HTTP server is implemented directly over POSIX sockets — accept loop with a ~100 ms poll tick, thread-per-connection handlers, `Connection: close`, no keep-alive — modeled on the MockServer precedent in tests/maintain/openai_compatible_llm_test.cpp. The only new link dependency is `Threads::Threads` for `std::thread` (apps/inspect/CMakeLists.txt, tests/inspect/CMakeLists.txt); there is no HTTP library and nothing vendored.

### 2. A single embedded offline page (web_page.hpp)

The UI is one self-contained HTML5 document in the `kWebPage` raw string: inline CSS + vanilla JS, no external assets, fully offline. It is a dark "lab instrument" UI with six tabs — Overview (stats, warnings, empty-store state), Tree (directory-style lazy expand via `/api/node/<id>/children`), Node (full untruncated text, specs, fidelity sparkline, embedding head, full embedding on demand), Flat (sortable, truncate toggle), Top (by loss/fidelity with an N control), and JSON (exact `format_json` output, full-vectors toggle, copy). A Reload button posts to `/api/reload`. The page and the server were specified together: the route contract in host.cpp is exactly what web_page.hpp consumes, and the two must not drift apart.

### 3. JSON API with snapshot + reload semantics

Routes: `GET /` (the page), `GET /api/stats`, `GET /api/root`, `GET /api/node/<id>` (`?full=1`), `GET /api/node/<id>/children`, `GET /api/flat` (`?truncate=N`), `GET /api/top?by=loss|fidelity&n=<k>`, `GET /api/json?full=0|1`, `POST /api/reload`. Malformed requests get 400, unknown routes 404, and connections beyond the 64-concurrent cap an immediate 503.

The server owns a `shared_ptr<const Inspection>` snapshot, swapped atomically under a mutex (build-then-swap). Every request copies the pointer once and serves entirely from that copy, so a concurrent reload can never tear a request. `POST /api/reload` rebuilds the snapshot through the same closure as boot — read-only store open, `load_tree` with the empty-store message becoming a valid EMPTY Inspection, calibration baselines, inspection walk. On failure it answers 500 and the old snapshot is kept; an empty store is legal and serves normally.

### 4. Host-mode CLI surface and seam reuse

`--port` and `--no-open` are host-only flags: given without `host`, they are a usage error instead of being silently ignored. Conversely, the formatting flags — `--node`, `--flat`, `--json`, `--full-vectors`, `--top-loss`, `--top-fidelity`, `--truncate` — are rejected in host mode, and the host-mode check runs before the non-host combination rules. The non-host CLI output is byte-identical to before.

The server reuses the existing inspect seam: `/api/json` is `format_json` output as-is, node routes go through `format_json`'s node-only branch, and `/api/top` ranks through `top_indices`. Two extensions were needed: `top_indices()` extracted from `format_top` (byte-identical output, pinned by `run_top_indices_consistency`), and the `format_json` node-only branch now honors `full_vectors` by exposing `own_embedding` (pinned by `run_json_node_full_vectors`).

### 5. Hardening and lifecycle

SIGINT/SIGTERM trigger clean shutdown through a `volatile sig_atomic_t` flag written by an async-signal-safe handler and polled in the accept loop's tick; all fds are closed on the main thread only — never inside a handler (fd-reuse race) — and handler threads are joined, never detached. Every accepted socket gets 5-second `SO_RCVTIMEO`/`SO_SNDTIMEO` so a stalled client cannot hang a handler forever; the listen socket carries `FD_CLOEXEC` so the forked xdg-open child never inherits it; the request header block is bounded (64 KB, slowloris defense). Bind failure is fatal and suggests `--port 0`.

### 6. Test seam — setr_host_test

tests/inspect/host_test.cpp seam-compiles `inspect.cpp` + `host.cpp` directly into the test (the same documented deviation as `setr_inspect_test`), runs a real `HostServer` on an ephemeral loopback port, and exercises the wire contract with a small POSIX-socket HTTP client — no libcurl, no subprocess. Fourteen groups cover the host-mode CLI surface, the two seam extensions' byte-identity, every route, reload success/failure (old snapshot kept), 404s, malformed-request 400, and the 64-cap 503. ctest went 17 → 18.

> **Amended 2026-09-06:** the C++ server, the embedded `kWebPage` document, and `setr_host_test` were removed in the Bun+TypeScript cutover — see the Amendment at the end.

## Consequences

1. **setr-inspect remains read-only.** The store is opened read-only at boot and on every reload; the server serves an in-memory snapshot. The web UI is a new capability, not a new write path.
2. **No dependency-surface change.** The hand-rolled server keeps the app pkg-config-clean at the cost of a deliberately small HTTP/1.1 subset: no keep-alive, no chunked encoding, no TLS — loopback-only, and the page is the only intended client.
3. **The page and the server are coupled by contract.** The routes in host.cpp and the fetches in web_page.hpp were specified together; changing one without the other breaks the UI. setr_host_test covers the server's wire contract, not the page's JavaScript, so that coupling lives on in the code.
4. **Browser auto-open is best-effort.** It depends on `xdg-open` being present; a missing binary or failed fork degrades to a warning and a printed URL, and `--no-open` opts out entirely.
5. **Reload is explicit, not automatic.** The page refreshes only on demand (Reload button); there is no polling and no watch on the DB file, keeping the server's store interaction strictly pull-based.

## Amendment 2026-09-06 — Bun+TypeScript cutover

The C++ implementation of the `host` subcommand (host.{hpp,cpp}, web_page.hpp, the setr_host_test wire tests, and the setr_inspect_test seam tests) is **removed**. `apps/inspect` is now the Bun+TypeScript port (formerly `apps/inspect-js`, package `setr-inspect`): `src/host.ts` + `src/serve.ts` own the loopback server and the host-mode boot, and the UI lives in `public/index.html` + `app.js` + `styles.css` instead of the `kWebPage` raw string. The app has no CMake target — it runs via Bun. Decisions 1–6 above describe the original C++ design and remain the historical rationale for the route contract, the snapshot+reload semantics, the host-mode CLI surface, and the hardening posture; the port keeps all of those.

Documented divergences in the port:

- No kMaxConnections 503 cap: Bun.serve multiplexes connections on its own event loop instead of thread-per-connection, so the hard cap has no meaningful analogue; overload surfaces as OS-level backpressure.
- No hand-rolled malformed-request 400 path: Bun.serve owns HTTP parsing, so an unparsable request never reaches the fetch handler.
- Snapshot swap is a plain reassignment: the handler and the reload run on one thread, so a reload can never tear a request mid-handler (the C++ mutex existed for its handler threads; there are none here).
- `/api/flat` and `/api/top` rows are re-serialized with JSON.stringify, so whole-number doubles render without the C++ `".0"` suffix (same parsed values); `/api/json` still serves the core `format_json` string verbatim.

Test gap: `setr_host_test` — the only live HTTP wire test — was removed together with the C++ sources. The Bun unit tests cover the parsing/format seams (CLI args, %.6g float rendering, UTF-8/truncation, top-N ranking) but do not exercise a live HTTP server, so the wire contract is currently untested end to end.

## Amendment 2026-09-09 — merged into apps/server (ADR-0026)

The Bun app moved and merged: `apps/inspect` is now `apps/server` (package `setr-server`), the merged app whose roles are the one-shot dump, `host` (this host), and the `mcp` role (ADR-0026). `src/serve.ts` was deleted — host boot lives solely in `src/index.ts` (`bun apps/server/src/index.ts --db <path> host`; the trailing-`host`-token compatibility in the parser remains). The host contract of Decisions 2–4 (loopback binding, tab set, snapshot + reload, host-only flags) is unchanged; the Chat tab now drives the in-process engine (ADR-0025, amended) instead of a spawned server.

## Clarification 2026-09-10 — the `Source:` line above is stale

The `**Source:**` line near the top still names `apps/inspect` and `src/serve.ts` as "the current implementation". That is no longer true and contradicts this ADR's own amendment below. The accurate mapping is:

| Named in the text above | Actual current path |
| --- | --- |
| `apps/inspect/src/host.ts` (Decision 2 host boot) | `apps/server/src/host.ts` |
| `apps/inspect/src/serve.ts` | **deleted** — host boot lives in `apps/server/src/index.ts` (the `host` role) |
| `apps/inspect/public/{index.html,app.js,styles.css}` | `apps/server/public/{index.html,app.js,styles.css}` |
| `apps/inspect/CMakeLists.txt`, `tests/inspect/CMakeLists.txt` | **deleted** — the app has no CMake target and runs via Bun |
| `setr-inspect --db <path> host` | `bun apps/server/src/index.ts --db <path> host` |

Only the paths changed. Decisions 1–6 (loopback-only binding, the embedded single page, the tab set, snapshot + reload, the host-only flags, the hardening posture) are the live contract and are implemented in `apps/server/src/host.ts` + `apps/server/public/`. The package name is `setr-server`; the `setr-inspect` binary and the `apps/inspect-js` intermediate name are both historical.
