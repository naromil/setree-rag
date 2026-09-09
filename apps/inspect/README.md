# setr-inspect

Read-only diagnostics inspector for SETree SQLite databases (Bun + TypeScript; no CMake target). Three surfaces over the same inspection data:

- **One-shot CLI dumps** — tree shape, per-node properties, faithfulness, health warnings.
- **Web host mode** — a loopback-only HTTP UI over the same data; never writes the DB.
- **Optional AI chat** — a CLI REPL and a web Chat tab that drive a spawned `setr-mcp-server`. This is the app's only write path: the chat itself can mutate the DB (see [AI chat mode](#ai-chat-mode)); plain inspection never does.

## Running

Requires [Bun](https://bun.sh); there is no CMake target and no build step — the TypeScript entries run directly. All commands below run from `apps/inspect/` (`bun apps/inspect/src/index.ts ...` from the repo root works too, which is how the e2e snapshot flow invokes it). Two entries share one argument parser (`src/cli.ts`) and one boot/reload closure:

- `src/index.ts` — one-shot dumps; the `host` positional switches it to host mode and `--chat` opts into the chat REPL.
- `src/serve.ts` — always host mode; a trailing `host` token is accepted for C++-shaped `... --db <path> host` invocations.

`--db <path>` is required and non-empty in every mode. Parse errors exit 1 with a `setr-inspect:` prefix and the usage text; `--help` prints the full usage.

## CLI mode

```sh
bun run src/index.ts --db <path> [options]
```

A formatting flag picks the output shape; a run with **no** formatting flag is the default one-shot inspection — a plain per-node tree dump at the default truncation. Chat is explicit opt-in via `--chat [path]` (see [AI chat mode](#ai-chat-mode)):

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
bun run src/index.ts --db kb.db                # flag-free: plain per-node tree dump
bun run src/index.ts --db kb.db --flat         # one line per node
bun run src/index.ts --db kb.db --node 42      # one node's properties
bun run src/index.ts --db kb.db --json --full-vectors
bun run src/index.ts --db kb.db --top-faithfulness 10
bun run src/index.ts --db kb.db --truncate 0   # full tree dump, no truncation
```

Combination rules are enforced, not silently resolved: `--json` and `--flat` are mutually exclusive; both exclude the `--top-*` flags, which are mutually exclusive among themselves; `--node` excludes `--flat` and `--top-*`; `--full-vectors` requires `--json` and excludes `--node`. Node text defaults to 60 characters (`--truncate <n>`; `0` disables truncation), and `--truncate <n>` at any value — including the 60 default — is just an explicit dump width: there is no implicit chat entry, so an explicit `--truncate 60` behaves exactly like the default. Text outputs append health warnings when the run finds anomalies.

The dumps open the database read-only (`bun:sqlite` `readonly: true`) — inspection never writes.

## Web host mode

```sh
bun run src/serve.ts --db kb.db             # host mode
bun run src/index.ts --db kb.db host        # same, via the `host` positional
```

- Binds `127.0.0.1` only — loopback, never `0.0.0.0`. Default port 8123 (`--port <n>`, 0–65535; `0` binds an ephemeral port and the real URL is printed). The server runs until SIGINT/SIGTERM (`Serving on <url>`, `press Ctrl-C to stop`).
- Opens your browser to the served URL by default (`xdg-open` / `open` / `start` per platform); `--no-open` opts out and `--open` is the explicit same-as-default. A failed open never stops the server.
- Tabs over the same read-only data the CLI dumps: Overview (tree health), Tree (lazy browser — one level per expand), Node, Flat, Top, JSON — plus Chat (07) when a chat config resolves; without one the Chat tab shows a settings form.
- **Reload** re-reads the DB into a fresh snapshot through the same closure boot uses (boot and reload cannot drift apart); a failing reload keeps the old snapshot and answers 500. Reload is explicit only — no polling and no watch on the DB file — and every read opens the DB read-only: the host never writes.
- Host-mode flags are host-only: `--port`/`--open`/`--no-open` given without host mode are usage errors, and every formatting flag is rejected in host mode.

## AI chat mode

The chat is the one deliberate exception to read-only: it spawns a real `setr-mcp-server` (one per session, lazily on first tool use, shared by the agent loop and the manual tool runner) with **no tool allowlist**, so `insert`, `build`, `reset`, and `setr_switch` are reachable and can mutate the store the inspector reads — a `reset` or `setr_switch` swaps the DB under open views (Reload re-reads). The semantics are recorded in [ADR-0025: Inspect chat mode](../../docs/adr/0025-inspect-chat-mode.md).

- Chat history is memory-only, never persisted; `/reset` (CLI) or Reset (web) clears it. The web host re-serves the transcript, so a page reload keeps the visible session.
- Manual tool runs are appended to the agent-visible history, so the agent sees them on its next turn.
- The chat talks to whatever database the config's `mcp.args` open — usually the inspected tree; the chat REPL accepts-and-ignores `--db` (documented wart).
- Booting the spawned server without `--llm-base-url` keeps the LLM-gated tools (`build`, `trigger_maintain`) disabled.

### Enablement

- **CLI:** `--chat [path]` enters the REPL — chat is explicit opt-in, so a flag-free run stays a one-shot inspection. `--chat <path>` uses that config file; a bare `--chat` starts at the first step of the resolution chain below.
- **Host:** the Chat tab is agentic when a config resolves; otherwise it shows the settings form (`chat is not configured`) and chat routes answer 404 except `/api/chat/status`.
- Config resolution order: the `--chat` config path when given → `SETR_INSPECT_CONFIG` (a non-empty value counts as given; empty = not given) → the default `apps/inspect/chat.config.json` when that file exists.
- When nothing resolves, the CLI walks an interactive field editor (empty input keeps the current value), requires `chat.base_url` and `mcp.command` to be complete, and saves the default path with mode 0600 before starting the session.

REPL commands: `/exit`, `/quit`, and `/q` end the session (prints `bye`), `/reset` clears history, `/tools` lists the MCP tools (name — description), `/tool <name> [json-args]` runs one tool manually — without json-args it prints the tool's name, description, and input schema instead (parity with the web Chat tab, which pre-builds an args template from each tool's schema), `/config` edits the config and saves + reloads the session, and `/help` prints this command list. The MCP server is never spawned for `/help` or `/exit`; it starts lazily on the first tool use (`/tools` or `/tool`).

### Config file

Strict JSON with two required objects, `chat` and `mcp` — an unknown key at any level fails the load (`config file <path>: ...`), mirroring the MCP server's strictness. The fields:

| Key                   | Required | Default | Notes                                            |
| --------------------- | -------- | ------- | ------------------------------------------------ |
| `chat.base_url`       | yes      | —       | OpenAI-compatible endpoint.                      |
| `chat.model`          |          | —       | Model id sent when set.                          |
| `chat.api_key`        |          | —       | Secret; env fallback `SETR_INSPECT_LLM_API_KEY`. |
| `chat.temperature`    |          | 0.0     | In [0, 2].                                       |
| `chat.max_tokens`     |          | 2048    | ≥ 1.                                             |
| `chat.context_window` |          | 32768   | ≥ 256.                                           |
| `chat.timeout_s`      |          | 600     | ≥ 1.                                             |
| `chat.system_prompt`  |          | —       | Sent with every request.                         |
| `mcp.command`         | yes      | —       | Spawned server binary.                           |
| `mcp.args`            | yes      | —       | argv array of non-empty strings.                 |
| `mcp.init_timeout_s`  |          | 120     | ≥ 1; initialize-handshake bound.                 |

The default path `apps/inspect/chat.config.json` is gitignored and may hold a secret `api_key` — the interactive editor writes it mode 0600, and the web settings view masks the stored key as `********` (a blank or masked key on save keeps the existing one). The key may also live in `SETR_INSPECT_LLM_API_KEY`, which is used only when the file omits `api_key`; a key in the file always wins, and an empty env value counts as not given. `chat.config.json` in this directory is the local, untracked example.

## Development

Bun + TypeScript with the app's own toolchain here (`package.json` + `bun.lock`, `tsconfig.json`, `eslint.config.mjs`, `.prettierrc.json`) — no CMake target. Tests live in `tests/`, mirroring `src/`: `tests/cli.test.ts`, `tests/chat_cli.test.ts`, `tests/inspect.test.ts`, `tests/json_float.test.ts`, and the chat module tests under `tests/chat/` (agent, config, guardrails, mcp_client, plus the `mcp_echo_server.ts` wire fixture). The four gates, run from this directory:

```sh
bun test            # the suite
bun run check       # tsc --noEmit
bun run lint        # eslint
bun run format:check  # prettier --check
```

Prettier governs everything except the `.prettierignore` entries — notably `public/` (hand-written 2-space style, still covered by eslint) and `chat.config.json` (local secrets). ESLint covers both `src/**/*.ts` (node + Bun globals) and `public/**/*.js` (browser globals), recommended-only rule sets.

## Pointers

- The root [README.md](../../README.md) — project context: repository layout, quickstarts, glossary, ADR index.
- [ADR-0025: Inspect chat mode](../../docs/adr/0025-inspect-chat-mode.md) — chat-mode semantics (config precedence, spawned-server mutation, memory-only history).
- [ADR-0016: Web Inspect Host](../../docs/adr/0016-web-inspect-host.md) — the web host contract (loopback binding, tab set, snapshot + reload).
