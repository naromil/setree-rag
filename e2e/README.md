# Real-Case Testing Workflow

End-to-end testing of the setr MCP tool surface through setr-server's AI chat simulated end-user agent (ADR-0025, amended; ADR-0026), against real text data and real LLMs. The simulated agent is an external OpenAI-compatible LLM inside the chat session; its only tools are the seven MCP tools of the **in-process engine** (the `mcp` surface of `apps/server` — no spawned child), configured in a local chat config file rather than a harness. The agent cannot read repo files, so test authenticity is structural (isolation by construction, not withheld information): this README and `prompts/` can be read freely.

## Layout

| Path                      | Purpose                                                                             |
| ------------------------- | ----------------------------------------------------------------------------------- |
| `chat.config.json`        | Local chat config (may hold secrets; untracked, mode 0600) — see Setup              |
| `test_doc.txt`            | Real testing data (user-provided document/transcript)                               |
| `setr.db`                 | SQLite knowledge store the chat's engine uses (the app's `--db`; generated; cleared by `reset`) |
| `extracted-assertions.md` | Generated extract output from prior rounds (numbered atomic assertions; gitignored) |
| `prompts/`                | Audited prompt text the build agent sends into chat sessions (`extract.md`, `tester.md`) |

This directory is mostly gitignored to exclude user-specific data; the shared resources (`README.md`, `prompts/`, the tracked `.omp/` skill copy) contain none.

## Roles

- **Build agent** — the orchestrator (the user's main coding-agent session): organizes the testing and fixes, composes the chat lines from the audited prompts, drives the chat CLI, and takes the read-only snapshots. It does NOT call the setr tools itself.
- **Simulated end-user agent** — the setr-server chat agent: an external LLM whose only tools are the setr MCP tools of the in-process engine. It cannot read files or run commands; it executes whatever the build agent's chat lines ask of it.

## Components

- **setr-server chat CLI** — `bun apps/server/src/index.ts --db e2e/setr.db --chat e2e/chat.config.json` (ADR-0025, amended): a line-based REPL where every non-command stdin line is exactly one user turn and EOF on stdin ends the session and closes the engine client (the engine is created lazily on first tool use; `/tools` and schema prints never boot it). Commands: `/exit` `/quit` `/q` end the session (prints `bye`), `/reset` clears in-session history, `/tools` lists the tools (`name — description`), `/tool <name> [json-args]` runs one tool manually (no json-args → prints the tool's input schema; manual results are appended to the agent-visible history), `/config` edits + reloads the config, `/help` prints this list. The database is the app's `--db` — the engine's store, never a config path (the old `mcp.args`/ignored-`--db` wart is gone).
- **Engine + MCP surface** — the C++ engine embedded in-process via `bun:ffi` (`apps/server/native/libsetr-engine.so`; ADR-0026), serving the seven MCP tools on the wire in locked order: `retrieve`, `trigger_maintain`, `insert`, `build`, `stats`, `reset`, `setr_switch` — older docs' `setr_`/`mcp__setr_*` names were harness-namespace shorthand, not wire names (only `setr_switch` is prefixed). `build`/`trigger_maintain` need the maintenance LLM; the rest do not. `setr_switch` hot-switches the tracked db (e.g. restoring a snapshot in-session). No allowlist — every tool is reachable and the store can be mutated.

## Prerequisites

- Engine lib built: `cmake --build build-release --target setr_engine` in the repo root (→ `build-release/apps/server/native/libsetr-engine.so`). The loader tries the repo build trees (`build-release/` then `build/`); `SETR_ENGINE_LIB` overrides. Debug-tree libs are ASan-instrumented and NOT supported under bun even with `LD_PRELOAD` (ADR-0026 §8) — the Release lib loads clean. The chat CLI runs via [Bun](https://bun.sh) (`apps/server`, no CMake target).
- An OpenAI-compatible endpoint for the chat agent (hosted or local) and one for the engine's maintenance tools (`build`/`trigger_maintain`) — may be the same endpoint. The maintenance key is the `SETR_LLM_API_KEY` env var, read engine-side — never in argv or the config file. The chat LLM key is `SETR_SERVER_LLM_API_KEY` (or the file's `chat.api_key`).

## Setup

Create `e2e/chat.config.json` (mode 0600) from this sample — the schema is strict (`chat` + `mcp` objects; an unknown key at any level fails the load with `config file <path>: unknown key …`; the retired spawn keys `mcp.command`/`mcp.args`/`mcp.init_timeout_s` now fail as unknown keys):

```json
{
  "chat": {
    "base_url": "https://opencode.ai/zen/go/v1",
    "model": "deepseek-v4-flash",
    "temperature": 0,
    "max_tokens": 4096,
    "context_window": 32768
  },
  "mcp": {
    "llm_base_url": "https://opencode.ai/zen/go/v1",
    "llm_model": "deepseek-v4-flash",
    "max_concurrency": 8
  }
}
```

- `chat.base_url`/`chat.model`: any OpenAI-compatible endpoint of your choice (hosted or local). Omit `chat.api_key` and export `SETR_SERVER_LLM_API_KEY` instead, or put the key in the file — a file key always wins; an empty env value counts as not given. The file is gitignored (`e2e/*`) and holds secrets: keep it mode 0600, never commit it.
- `chat.system_prompt` (optional): the audited simulated-agent persona lives in `e2e/prompts/tester.md` — embed its text with newlines escaped (`\n`) to activate it.
- `chat.max_tokens`: the 2048 default truncates long extraction replies (a ~30-assertion extract can exceed it); the sample raises it to 4096.
- `chat.context_window`: a single message that exceeds `context_window − system − 256` tokens is hard-truncated (token estimate `chars/4`, ~4 chars/token, `\n[...truncated]` suffix). Keep the biggest inline document under ~4× that budget in characters, or raise `context_window`.
- `mcp.*` (optional) carries the engine's option fields — the maintenance LLM endpoint (`llm_base_url`/`llm_model`; enables `build`/`trigger_maintain`) and knobs (`max_concurrency`, `default_budget`, …). Leave them empty to use the CLI flags. The database is NOT configured here: it is always the chat command's `--db` (the engine's store — run from the repo root so `e2e/setr.db` resolves).

## Running a real-case test

The build agent reads the session's stdout stream — every event is one line: `> ` prompts mark input lines; assistant replies print raw; agent tool calls echo `-> tool <name> <args>`, their results `[tool] …`; manual runs `[manual] …`; session notes `[system] …`; failures `[error] …`.

**(a) One-shot scripted steps** — pipe the step's lines (each line = one user turn; EOF ends the session cleanly):

```sh
printf '%s\n' '<line1>' '<line2>' | bun apps/server/src/index.ts --db e2e/setr.db --chat e2e/chat.config.json
```

A plumbing check needing no LLM (manual runs, then exit):

```sh
printf '%s\n' '/tool stats {}' '/tools' '/exit' | bun apps/server/src/index.ts --db e2e/setr.db --chat e2e/chat.config.json
```

**(b) Interactive terminal sessions** — run the same command without piping for exploratory rounds; `/reset` clears history mid-session.

**(c) Per-round loop** — mapped 1:1 from the pre-chat flow; every step is now a chat line or command (the build agent orchestrates, the chat agent executes):

1. `reset` with an `archive_path` when comparing rounds (e.g. `build-1.db`) — as a chat message ("start a fresh round: call reset with archive_path build-1.db, then stats") or a manual `/tool reset {"archive_path": "build-1.db"}` line (manual runs are appended to the agent-visible history). Reset guarantees a clean store with no server restart. The handler rejects filesystem-unsafe misuse as isError results (blank `archive_path`; destination canonically equal to the db or its `-wal`/`-shm`/`-journal` sidecars; already-existing destination — no clobber); once those pass, the ack is "reset queued" and the engine's `maintenance_run` (on the Bun Worker) archives and resets asynchronously, including the db-dependent guards (read-only store, WAL-mode db) — those rejections surface in the run's `payload.failures` (warned on stderr), not as tool errors. The archive copy happens before any destructive step, so a copy failure destroys nothing.
2. `stats` — confirm the store is empty.
3. build / insert (per the task messages below).
4. `stats`.
5. Snapshot — step (e), by the build agent outside chat.
6. `retrieve`.
7. `trigger_maintain`.
8. Compare results across rounds: pass the other round's db to `inspect` mode (`setr_switch` is only for in-session restoration).

**(d) The 8-tool-round cap** — each user turn allows at most 8 model→tool round trips. If the 8th round is also a tool call, the turn stops and prints `[system] tool round limit (8) reached; stopping this turn`; send a follow-up line (e.g. `continue inserting the remaining assertions`) to resume. Worked example — a 30-assertion store inserted one `insert` call at a time: 8 inserts, then a continuation for 8 more, another for 8 more, and a third for the remaining 6 plus the agent's answer: 30 inserts = 4 turns. Manual `/tool` runs do not count toward the cap (they are not model→tool round trips).

**(e) Snapshots** — taken by the BUILD agent outside chat through the one-shot inspector (`inspect` mode):

```sh
bun apps/server/src/index.ts --db e2e/setr.db inspect --json
```

Formatting flags are valid only in `inspect` mode; within it `--node` cannot combine with `--flat`/`--top-*`, `--json` cannot combine with `--flat`, and `--top-*` cannot combine with `--json`/`--flat`. Snapshots can sit in `e2e/` temporarily; afterwards move them into the latest `e2e/v*/` with meaningful naming reflecting the tested case and order (e.g. `insert_30_after_build_2.db`).

**(f) Single-line constraint** — a chat turn is one stdin line, so any inline document must be flattened to one line before piping: collapse paragraph breaks and hard newlines to single spaces. Verify the flattened length stays under the hard-truncate budget of `chat.context_window` (see Setup), or raise `context_window`. This applies to extraction — the document rides in the message, since the agent has no file access.

**(g) Task messages** — composed by the build agent from the audited prompts (tool names are the wire names `/tools` lists):

- **Extract**: flatten the rules of `prompts/extract.md` (unchanged: never merge multiple facts into one sentence / never add inference; ADR-0004: one single-sentence atomic assertion, optimistically ≤30 words, no hard maximum, self-contained) into one line with the subject and the flattened document inline, e.g. `Extract 30 core atomic facts from the document below about <subject> as a list of single-sentence assertions. Rules: <flattened extract.md> Document: <flattened document>`. The reply is the numbered list; the build agent saves it to `extracted-assertions.md` (the agent cannot write files).
- **Store**: a chat line giving incremental insertions in simulated real conversations — `Insert each of the following assertions with the insert tool, one per call, then confirm with stats: <assertions inline>` — watching the round cap (d).
- **Build**: `Call the build tool with these assertions: <assertions inline>` after mass extractions or when a rebuild is needed (needs the maintenance LLM; ≥2 assertions; only into an empty store).
- **Retrieve**: `Using the retrieve tool, answer: <question> — quote the retrieved assertions`.
- **Maintain**: `Call trigger_maintain, then stats again`.

## Pitfalls

- **Line-based turns**: one stdin line = one user turn — flatten multi-line content (f) or split across lines.
- **8-round cap**: a turn stops after 8 model→tool round trips with a `[system]` note; send continuation lines for bulk inserts.
- **Memory-only history**: history lives in the session process; a fresh process starts blank and `/reset` clears it in-session — run one session per round or re-send context.
- **EOF ends the session**: stdin EOF closes the engine client (the engine is destroyed; queued mutations are dropped) — pipe a whole step in one shot or run interactively.
- **No file access**: the agent cannot read `test_doc.txt` — documents travel inline; authenticity is structural.
- **The store is the app's `--db`**: the engine always works on the chat command's `--db` — keep every command in a round on the same path (compare other paths through `inspect` mode).
- **Config strictness + secrets**: unknown keys fail the load (the retired `mcp.command`/`mcp.args` keys included); `chat.config.json` may hold a key — mode 0600, never commit (or use `SETR_SERVER_LLM_API_KEY`).
- **Engine LLM gating**: no `llm_base_url` (CLI or config `mcp.llm_base_url`) → `build`/`trigger_maintain` disabled; the maintenance key comes from `SETR_LLM_API_KEY`.
- **Engine lib**: without the lib (or with `SETR_ENGINE_LIB` mis-set) tool runs surface `mcp: cannot load engine library (tried: …)` / `mcp: engine failed to start: …` error events; Debug-tree libs are ASan-instrumented and unsupported under bun (even with `LD_PRELOAD` — ADR-0026 §8).
- Don't benchmark or stress-test through the chat agent — it's an end-user simulation, not a load harness.
