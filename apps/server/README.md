# setr-server

The merged SETree app (Bun + TypeScript, package `setr-server`): the stdio MCP server (the default role), a one-shot DB inspector, and a loopback web host with an in-process AI chat — all over the C++ engine embedded in-process via `bun:ffi` (see [The engine](#the-engine)). Three role positionals share one argument parser (`src/cli.ts`):

- **default (no role positional)** — the stdio MCP server (the seven tools), protocol in TS, compute in the engine. The explicit positional `mcp` is the same role.
- **`inspect`** — one-shot CLI dumps: tree shape, per-node properties, faithfulness, health warnings. The formatting flags are valid only here.
- **`host`** — a loopback-only HTTP UI over the same data (never writes) plus the Chat tab.

## The engine

The C++ compute engine (embedding/retrieval/insert/build/maintenance/worker) is a CMake shared lib, `apps/server/native` → `build[/-release]/apps/server/native/libsetr-engine.so` (target `setr_engine`; extern-C API `setr_engine_{create,call,destroy,free}` — see [ADR-0026](../../docs/adr/0026-setr-server-ts-mcp-ffi-engine.md)). Bun loads it with `bun:ffi` (sync calls; every engine op is bounded by the engine's own caps). Build it with:

```sh
cmake --build build-release --target setr_engine
```

The loader resolves the lib from the repo build trees (`build-release/` first, then `build/`); `SETR_ENGINE_LIB` overrides the path. **Use the Release-tree lib for bun runs** — Debug-tree libs are ASan/UBSan-instrumented and do NOT work under bun: loading one without the sanitizer runtimes aborts, and even with `LD_PRELOAD` an ASan-instrumented lib crashed at a C++ exception boundary inside the engine on this toolchain. Point bun at the Release lib:

```sh
export SETR_ENGINE_LIB="$PWD/build-release/apps/server/native/libsetr-engine.so"
```

The engine is created lazily inside the first tool call (chat/host); the default `mcp` role creates it eagerly at boot and fails fast.

## Running

Requires [Bun](https://bun.sh); no CMake target for the TS side — the entry runs directly. All commands below run from `apps/server/` (`bun apps/server/src/index.ts ...` from the repo root works too). `--db <path>` is required and non-empty in every role. Parse errors exit 1 with a `setr-server:` prefix and the usage text; `--help` prints the full usage.

## MCP mode (default role)

```sh
bun run src/index.ts --db kb.db [engine options]        # the default role
bun run src/index.ts --db kb.db mcp [engine options]    # the explicit spelling
```

Serves the MCP 2025-06-18 protocol over stdio (newline-delimited JSON-RPC; see [src/mcp](../../apps/server/src/mcp) and [ADR-0026](../../docs/adr/0026-setr-server-ts-mcp-ffi-engine.md)): one line in, one line out, EOF ends the server (exit 0). The seven tools, in locked order: `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`, `reset`, `setr_switch`. The engine boots **eagerly** — a create failure is fatal (`setr-server: fatal: <detail>`, exit 1) — and its warnings print to stderr as `setr-server: warning: <w>`.

Engine options (accepted in every role, meaningful wherever the engine boots — `mcp`, host chat, `--chat`): `--model`, `--vocab`, `--llm-base-url`, `--llm-model`, `--llm-api-key` (never echoed), `--llm-timeout`, `--beta`, `--tau`, `--default-budget`, `--max-concurrency`, `--context-window`, `--config` (startup config JSON; env `SETR_CONFIG`; built-in defaults — CLI > file > built-ins). The `mcp` role is exclusive with `--chat`; the formatting flags require `inspect` mode and the host companions (`--port`/`--open`/`--no-open`) require `host` mode.

## Inspect mode (`inspect`)

```sh
bun run src/index.ts --db <path> inspect [options]
```

A formatting flag picks the output shape; `inspect` with **no** formatting flag is the plain per-node tree dump at the default truncation:

| Option                   | Meaning                                                             |
| ------------------------ | ------------------------------------------------------------------- |
| `--db <path>`            | SQLite database holding the tree (required, non-empty).             |
| `--node <id>`            | Inspect a single node by id.                                        |
| `--flat`                 | Flat listing of all nodes.                                          |
| `--json`                 | Machine-readable dump.                                              |
| `--full-vectors`         | Include full embedding vectors (requires `--json`).                 |
| `--top-loss <n>`         | Top-n nodes by loss (n ≥ 1).                                        |
| `--top-fidelity <n>`     | Top-n nodes by fidelity (n ≥ 1).                                    |
| `--top-faithfulness <n>` | Top-n nodes by lowest faithfulness (n ≥ 1).                         |
| `--truncate <n>`         | Node-text width for the tree dump, `--flat`, and `--top-*` outputs. |
| `--help`                 | Print the usage text.                                               |

```sh
bun run src/index.ts --db kb.db inspect                # no formatting flag: plain per-node tree dump
bun run src/index.ts --db kb.db inspect --flat         # one line per node
bun run src/index.ts --db kb.db inspect --node 42      # one node's properties
bun run src/index.ts --db kb.db inspect --json --full-vectors
bun run src/index.ts --db kb.db inspect --top-faithfulness 10
bun run src/index.ts --db kb.db inspect --truncate 0   # full tree dump, no truncation
```

The formatting flags are valid ONLY in `inspect` mode — passing one without the positional is a usage error (`option <flag> requires inspect mode`), and in `mcp`/host mode it is `option <flag> cannot be combined with <role> mode`. `inspect` is exclusive with `host`, `mcp`, and `--chat`. Within the mode the combination rules are enforced, not silently resolved: `--json` and `--flat` are mutually exclusive; both exclude the `--top-*` flags, which are mutually exclusive among themselves; `--node` excludes `--flat` and `--top-*`; `--full-vectors` requires `--json` and excludes `--node`. Node text defaults to 60 characters (`--truncate <n>`; `0` disables truncation). Text outputs append health warnings when the run finds anomalies. The dumps open the database read-only (`bun:sqlite` `readonly: true`) — inspection never writes.

## Web host mode

```sh
bun run src/index.ts --db kb.db host
```

- Binds `127.0.0.1` only — loopback, never `0.0.0.0`. Default port 8123 (`--port <n>`, 0–65535; `0` binds an ephemeral port and the real URL is printed). The server runs until SIGINT/SIGTERM (`Serving on <url>`, `press Ctrl-C to stop`).
- Opens your browser to the served URL by default (`xdg-open` / `open` / `start` per platform); `--no-open` opts out and `--open` is the explicit same-as-default. A failed open never stops the server.
- Tabs over the same read-only data the inspector dumps: Overview (tree health), Tree (lazy browser — one level per expand), Node, Flat, Top, JSON — plus Chat when a chat config resolves; without one the Chat tab shows a settings form.
- **Reload** re-reads the DB into a fresh snapshot through the same closure boot uses (boot and reload cannot drift apart); a failing reload keeps the old snapshot and answers 500. Reload is explicit only — no polling and no watch on the DB file — and every read opens the DB read-only: the host never writes.
- Host-mode flags are host-only: `--port`/`--open`/`--no-open` given without host mode are usage errors, and every formatting flag (valid only in `inspect` mode) is rejected in host mode.

## AI chat mode

Chat is the one deliberate exception to read-only: it drives the **in-process engine** (no spawned child) with **no tool allowlist**, so `insert`, `build`, `reset`, and `setr_switch` are reachable and can mutate the store the inspector reads — a `reset` or `setr_switch` swaps the DB under open views (Reload re-reads). The engine's db is always the app's `--db` (the old "chat ignores --db" wart is gone). Semantics are recorded in [ADR-0025: Inspect chat mode](../../docs/adr/0025-inspect-chat-mode.md) (amended) and [ADR-0026](../../docs/adr/0026-setr-server-ts-mcp-ffi-engine.md).

- Chat history is memory-only, never persisted; `/reset` (CLI) or Reset (web) clears it. The web host re-serves the transcript, so a page reload keeps the visible session.
- Manual tool runs are appended to the agent-visible history, so the agent sees them on its next turn.
- The engine is created lazily on the first tool use: `/tools` and `/tool <name>` (schema print) work without it; the first real run prints the create warnings to stderr (`setr-server: warning: ...`).
- The maintenance LLM (`build`, `trigger_maintain`) is enabled by `--llm-base-url` (or the chat config's `mcp.llm_base_url`); its key comes from `SETR_LLM_API_KEY` (or `--llm-api-key`), never from the config file.

### Enablement

- **CLI:** `--chat [path]` enters the REPL — chat is explicit opt-in; `--chat` is exclusive with the `inspect` positional and with `mcp`. `--chat <path>` uses that config file; a bare `--chat` starts at the first step of the resolution chain below.
- **Host:** the Chat tab is agentic when a config resolves; otherwise it shows the settings form (`chat is not configured`) and chat routes answer 404 except `/api/chat/status`.
- Config resolution order: the `--chat` config path when given → `SETR_SERVER_CONFIG` (a non-empty value counts as given; empty = not given) → the default `apps/server/chat.config.json` when that file exists.
- When nothing resolves, the CLI walks an interactive field editor (empty input keeps the current value), requires `chat.base_url` to be complete, and saves the default path with mode 0600 before starting the session.

REPL commands: `/exit`, `/quit`, and `/q` end the session (prints `bye`), `/reset` clears history, `/tools` lists the MCP tools (name — description), `/tool <name> [json-args]` runs one tool manually — without json-args it prints the tool's name, description, and input schema instead (parity with the web Chat tab, which pre-builds an args template from each tool's schema), `/config` edits the config and saves + reloads the session, and `/help` prints this command list.

### Config file

Strict JSON with two objects, `chat` and `mcp` — an unknown key at any level fails the load (`config file <path>: ...`). `chat.*` configures the chat LLM; `mcp.*` carries the engine option fields (all optional — leave empty to use the CLI flags / engine defaults):

| Key                    | Required | Default | Notes                                                      |
| ---------------------- | -------- | ------- | ---------------------------------------------------------- |
| `chat.base_url`        | yes      | —       | OpenAI-compatible endpoint.                                |
| `chat.model`           |          | —       | Model id sent when set.                                    |
| `chat.api_key`         |          | —       | Secret; env fallback `SETR_SERVER_LLM_API_KEY`.            |
| `chat.temperature`     |          | 0.0     | In [0, 2].                                                 |
| `chat.max_tokens`      |          | 2048    | ≥ 1.                                                       |
| `chat.context_window`  |          | 32768   | ≥ 256.                                                     |
| `chat.timeout_s`       |          | 600     | ≥ 1.                                                       |
| `chat.system_prompt`   |          | —       | Sent with every request.                                   |
| `mcp.model`            |          | —       | ONNX embedding model path.                                 |
| `mcp.vocab`            |          | —       | Tokenizer vocab path.                                      |
| `mcp.llm_base_url`     |          | —       | Maintenance LLM base URL (enables build/trigger_maintain). |
| `mcp.llm_model`        |          | —       | Maintenance LLM model id.                                  |
| `mcp.llm_timeout_s`    |          | —       | ≥ 1, ≤ LONG_MAX/1000.                                      |
| `mcp.beta` / `mcp.tau` |          | —       | Finite numbers.                                            |
| `mcp.default_budget`   |          | —       | ≥ 1.                                                       |
| `mcp.max_concurrency`  |          | —       | ≥ 0.                                                       |
| `mcp.context_window`   |          | —       | ≥ 1.                                                       |

The retired spawn keys `mcp.command`/`mcp.args`/`mcp.init_timeout_s` are gone — they now fail the load as unknown keys (ADR-0026). The default path `apps/server/chat.config.json` is gitignored and may hold a secret `chat.api_key` — the interactive editor writes it mode 0600, and the web settings view masks the stored key as `********` (a blank or masked key on save keeps the existing one). The key may also live in `SETR_SERVER_LLM_API_KEY`, which is used only when the file omits `api_key`; a key in the file always wins, and an empty env value counts as not given.

## Development

Bun + TypeScript with the app's own toolchain here (`package.json` + `bun.lock`, `tsconfig.json`, `eslint.config.mjs`, `.prettierrc.json`) — the C++ engine lib is the only CMake piece. Tests live in `tests/`, mirroring `src/`: `tests/cli.test.ts`, `tests/roles.test.ts` (role dispatch against the real entry — the default role is the MCP server, `inspect` is the one-shot dumps, the formatting flags stay inspect-only), `tests/chat_cli.test.ts`, `tests/inspect.test.ts`, `tests/json_float.test.ts`, the MCP suite under `tests/mcp/` (protocol mirror + registry byte-pins + engine adapter with a fake loader — bun test never dlopens the engine lib), and the chat module tests under `tests/chat/`. The four gates, run from this directory:

```sh
bun test            # the suite
bun run check       # tsc --noEmit
bun run lint        # eslint
bun run format:check  # prettier --check
```

Prettier governs everything except the `.prettierignore` entries — notably `public/` (hand-written 2-space style, still covered by eslint) and `chat.config.json` (local secrets). ESLint covers both `src/**/*.ts` (node + Bun globals) and `public/**/*.js` (browser globals), recommended-only rule sets.

## Pointers

- The root [README.md](../../README.md) — project context: repository layout, quickstarts, glossary, ADR index.
- [ADR-0026: Merge MCP server into apps/server](../../docs/adr/0026-setr-server-ts-mcp-ffi-engine.md) — the merge decision (topology, TS protocol port, FFI engine, config/env renames, in-process chat) and the default-role amendment.
- [ADR-0025: Inspect chat mode](../../docs/adr/0025-inspect-chat-mode.md) — chat-mode semantics (amended for the in-process engine).
- [ADR-0016: Web host](../../docs/adr/0016-web-inspect-host.md) — the web host contract (loopback binding, tab set, snapshot + reload).
