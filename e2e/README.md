# Real-Case Testing Workflow

End-to-end testing of the setr MCP server through a simulated end-user agent (subagent `setr-tester`), against real text data and a real LLM.
The subagent itself, which is exposed to setr MCP tools, should not read this README document so that real-case test authenticity can be ensured.

## Layout

| Path                      | Purpose                                                                             |
| ------------------------- | ----------------------------------------------------------------------------------- |
| `test_doc.txt`            | Real testing data (user-provided document/transcript)                               |
| `setr.db`                 | SQLite knowledge store used by the MCP server (generated; cleared by `setr_reset`)  |
| `extracted-assertions.md` | Generated extract output from prior rounds (numbered atomic assertions; gitignored) |
| `prompts/`                | Fixed, audited task prompts given to `setr-tester` (currently `extract.md`)         |

This directory is mostly gitignored to exclude user-specific testing documents and database.
The shared resources should not contain any information regarding these user-specific content.

## Roles

- **Build agent** — the orchestrator: communicates with the user, organizes the overall testing and fixes, writes the task prompts, and dispatches the `setr-tester` subagent. It does NOT run the setr tools itself.
- **setr-tester** — executes the steps: extract (reads `test_doc.txt` per the extract prompt), store (`setr_insert`), build (`setr_build`), retrieve (`setr_retrieve`), maintain (`setr_trigger_maintain`), snapshot (`setr-inspect`), and reset (`setr_reset`).

## Harness configuration

An omp format project-level config is present in this directory for reference. Other harness such as OpenCode can be configured manually.

| Example Harness | MCP server                                        | Tester agent                 | Test skill                                    |
| --------------- | ------------------------------------------------- | ---------------------------- | --------------------------------------------- |
| **omp**         | `.omp/mcp.json` (`mcpServers.setr`, priority 100) | `.omp/agents/setr-tester.md` | `.omp/skills/setr-real-case-testing/SKILL.md` |

OMP discovers `/.omp/` automatically when you start `omp` in the repo root (`/.omp/mcp.json` + `/.omp/agents/` + `/.omp/skills/`); `e2e/.omp/` is the tracked reference copy kept in sync (both trees byte-identical; keep them in sync).

## Components

- **`setr-tester`** — simulated end-user subagent. omp: defined in `.omp/agents/setr-tester.md` with `tools: [read, glob, grep, bash, mcp__setr_*]` (deny-by-allowlist); opencode: defined in its `agents/setr-tester.md` with `*: deny` + explicit `setr_*` / `bash` allow. In both harnesses it is a blank "random end-user agent": no skills, no web, no repo knowledge; it only executes the task prompt it is given.
- **MCP server `setr`** — local stdio server `setr-mcp-server`, spawned by your harness at session start, pointing at `e2e/setr.db`. Tools, in registration order: `setr_retrieve`, `setr_trigger_maintain`, `setr_insert`, `setr_build`, `setr_stats`, `setr_reset`, `setr_switch` (hot-switches the tracked database from another setr db — e.g. restoring a snapshot or loading an archived tree). LLM endpoint: any OpenAI-compatible endpoint of your choice (hosted or local), selected via `--llm-base-url` / `--llm-model` / `--max-concurrency` (see Prerequisites). omp entry: `.omp/mcp.json` (`command` string + `args` array, `timeout: 300000`); opencode entry: `opencode.jsonc` `command` array, `type: local`.

## Prerequisites

- Binaries built: `cmake --build build` (in the repo root).
- LLM for `setr_build` / `setr_trigger_maintain`:
  - Any OpenAI-compatible endpoint of your choice (hosted or local), configured via the `--llm-base-url`, `--llm-model`, and `--max-concurrency` flags of the `setr` MCP server entry in your harness configuration. Optionally set `SETR_LLM_API_KEY` (or pass `--llm-api-key`, which overrides the env var; the env var keeps the secret out of argv). The env var alone does NOT switch providers — it only supplies the key for whatever `--llm-base-url` points at.

## Running a real-case test

1. Start your harness with the configuration that registers the `setr` MCP server and the `setr-tester` agent. omp: `omp` in the repo root (auto-loads `.omp/mcp.json` etc.; run `/mcp` to verify `setr` is connected); If the subagent doesn't exist yet, the build agent should suggest creating one for the user.
2. The build agent organizes the test and dispatches `setr-tester` with a task prompt; the tester executes every step below — the build agent does not call the setr tools itself.
3. **Reset — tester-invoked, at the start of each test round**: like `setr-inspect` (a read-only probe), `setr_reset` is called BY the tester to guarantee a clean store — no restart required, even though the MCP server holds the db open for the whole session. Pass `archive_path` (e.g. `build-1.db`, `build-2.db`) to snapshot the previous round's db for side-by-side comparison. The handler rejects filesystem-safe misuse as isError results (a blank `archive_path`, an archive destination that canonically equals the db or its `-wal`/`-shm`/`-journal` sidecars, an already-existing destination — no clobber); once those pass, the ack is "reset queued" and the WORKER performs the archive and the destructive reset asynchronously, including the db-dependent guards (a read-only store "reset requires a read-write store", a WAL-mode db "reset supports rollback-journal dbs") — those rejections surface in the worker log, not as tool errors. The archive copy happens before any destructive step, so a copy failure destroys nothing.
4. **Suggested per-round loop** (all steps executed by the tester):
   1. `setr_reset` (pass `archive_path` when comparing rounds)
   2. `setr_stats` — confirm the store is empty
   3. build / insert (per the task prompts below)
   4. `setr_stats`
   5. `setr-inspect` snapshot
   6. `setr_retrieve`
   7. `setr_trigger_maintain`
   8. compare results across rounds (pass other database to `setr-inspect`, no need to `setr-switch`)
5. Task prompts (composed by the build agent):
   - **Extract**: give instructions from `prompts/extract.md` with specified documents and subjects → the subagent returns atomic assertions extracted from the document (`prompts/extract.md`: never merge multiple facts into one sentence / never add inference; ADR-0004: one single-sentence atomic assertion, optimistically ≤30 words (no hard maximum), self-contained).
   - **Store**: give incremental insertions in simulated real conversations → the subagent inserts each assertion via `setr_insert` and confirms with `setr_stats`.
   - **Build**: ask the subagent to call `setr_build` after mass extractions or when a rebuild is needed (needs the LLM; requires ≥2 assertions).
   - **Retrieve**: ask a question, e.g. "Using `setr_retrieve`, answer: [question] — quote the retrieved assertions".
   - **Maintain**: ask the subagent to call `setr_trigger_maintain`, then `setr_stats` again.
6. Ask the subagent to generate a read-only snapshot after any major step: `build/apps/inspect/setr-inspect --db e2e/setr.db --json`. Note the flags are exclusive: `--node` cannot combine with `--flat`/`--top-*`, `--json` cannot combine with `--flat`, and `--top-*` cannot combine with `--json`/`--flat`. The subagent should report honestly and without inference because it might not understand the task purpose.
7. Snapshots can be stored in `e2e/` temporarily. After used, move the snapshots to the latest `e2e/v*/` with meaningful naming that reflects the specific tested cases or functions and the order (e.g. `insert_30_after_build_2.db`).

## Pitfalls

- The `setr-tester` agent is deliberately isolated. omp: `tools:` allowlist `read`/`glob`/`grep`/`bash` (for `setr-inspect`) + `mcp__setr_*` only; opencode: `skill`/`webfetch`/`websearch`/`task`/`edit`/`write` denied and `*`: `deny` with `setr_*` allow. Only read tools, `setr_*` MCP tools and `setr-inspect` are allowed — the agent must not learn the repo via other tools.
- Config changes require the harness to restart to take effect (omp: MCP changes via `/mcp reload` or restart, agent/skill changes via restart; opencode: restart required).
- Don't benchmark or stress-test through the tester — it's an end-user simulation, not a load harness.
