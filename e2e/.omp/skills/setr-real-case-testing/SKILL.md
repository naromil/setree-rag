---
name: setr-real-case-testing
description: Run end-to-end real-case tests of the SETree (setr) RAG stack through setr-inspect's AI chat simulated agent CLI (build agent drives the chat CLI; the chat agent executes the setr MCP tools via the spawned setr-mcp-server). References e2e/README.md.
---

# Setr Real-Case Testing

> **Load this skill** when the user asks to test the SETree (setr) RAG stack end-to-end in a real case (the setr MCP server through setr-inspect's AI chat simulated agent, against real text data and real LLMs).

## Source of truth

Read **`e2e/README.md`** first — it is the canonical workflow document and overrides anything summarized here. This skill has two byte-identical copies: the tracked `e2e/.omp/skills/setr-real-case-testing/SKILL.md` and the gitignored root `.omp/skills/setr-real-case-testing/SKILL.md` live copy — keep them in sync. `e2e/` holds user-specific data and is NOT part of ctest.

## Setup (one-time)

- Binaries built: `cmake --build build` in the repo root; the inspect chat CLI runs via bun (no CMake target).
- Create `e2e/chat.config.json` (mode 0600) per the README sample: `chat.base_url` / `chat.model` / `chat.temperature` / `chat.max_tokens` / `chat.context_window` (optional `chat.api_key`, optional `chat.system_prompt` from `e2e/prompts/tester.md`), and `mcp.command` = the absolute path to `build/apps/mcp-server/setr-mcp-server` with `mcp.args`: `--db e2e/setr.db`, `--llm-base-url <endpoint>`, `--llm-model <model>`, `--max-concurrency 8`.
- LLM endpoints: an OpenAI-compatible endpoint for the chat agent and one for the spawned server's maintenance tools (`build`, `trigger_maintain`) — may be the same endpoint. The maintenance key comes from the env var `SETR_LLM_API_KEY` inherited by the spawned server, never from `mcp.args`; the chat key may live in `chat.api_key` or `SETR_INSPECT_LLM_API_KEY`.

## Running a real-case test

1. The build agent drives the chat CLI — `bun apps/inspect/src/index.ts --db e2e/setr.db --chat e2e/chat.config.json` — with piped stdin lines (each line is one user turn; stdin EOF ends the session) or interactively for exploratory rounds. The build agent never calls the setr tools itself; the chat agent (an external LLM with no file access) does, through the spawned setr-mcp-server.
2. Per-round loop, one step per chat turn or session: `reset` (with `archive_path` when comparing rounds) → `stats` (confirm the store is empty) → build/insert → `stats` → snapshot → `retrieve` → `trigger_maintain` → compare results across rounds.
3. **8-tool-round cap**: each user turn allows at most 8 model→tool round trips; after the 8th the turn stops with `[system] tool round limit (8) reached; stopping this turn`. Send a follow-up line (e.g. "continue inserting the remaining assertions") to resume. A 30-assertion store inserted one `insert` call at a time needs 4 turns (8 + 8 + 8 + 6).
4. Snapshots are taken by the BUILD agent outside chat: `bun apps/inspect/src/index.ts --db e2e/setr.db --json` (flags are exclusive — see the README).
5. Task messages are composed by the build agent from the audited prompts (extract = flattened `e2e/prompts/extract.md` rules + the document inline; store / build / retrieve / maintain patterns in the README).

## Pitfalls

- One turn is one line: flatten inline documents to a single line (paragraph breaks become single spaces) and keep them under the hard-truncate budget of `chat.context_window` (see README).
- Memory-only history: history lives in the chat-session process — a fresh process starts blank, so run one session per round or re-send the needed context.
- EOF on stdin ends the session and closes the MCP client; `--db` is accepted-and-ignored in chat mode (the database comes from `mcp.args`).
- Config strictness: unknown keys fail the load; `chat.config.json` may hold secrets — keep it mode 0600 and never commit it.
- Booting the spawned server without `--llm-base-url` keeps `build` / `trigger_maintain` disabled.
- Don't benchmark or stress-test through the chat agent — it's an end-user simulation, not a load harness.
