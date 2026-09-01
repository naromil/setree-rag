---
name: setr-real-case-testing
description: Run end-to-end real-case tests of the SETree (setr) RAG stack via the omp project config (build agent orchestrates and dispatches setr-tester, which executes all setr_* tools). References e2e/README.md.
---

# Setr Real-Case Testing

> **Load this skill** when the user asks to test SETree RAG in a real case (end-to-end test of the setr MCP server against real data and a real LLM).

## Source of truth

Read **`e2e/README.md`** first — it is the canonical workflow document and overrides anything summarized here. This skill is the omp-native mirror of the opencode `ws` profile skill; the opencode definitions remain at `~/.config/opencode/profiles/ws/` for reference. This directory (`e2e/`) is gitignored (user-specific data) and NOT part of ctest.

## Setup (one-time)

- Binaries built: `cmake --build build` in the repo root.
- The `setr` MCP server entry lives in this repo's **`.omp/mcp.json`** (local stdio, db = `e2e/setr.db`). OMP discovers it automatically when you start `omp` in the repo root — no `--profile` flag needed. The same entry exists in the opencode `ws` profile (`~/.config/opencode/profiles/ws/opencode.jsonc`) for opencode users.
- LLM endpoint for `setr_build` / `setr_trigger_maintain`:
  - Current: `https://opencode.ai/zen/go/v1` + `deepseek-v4-flash` (`--max-concurrency 500`) — public data.
  - Local switch (private data): `ollama serve` on 127.0.0.1:11434 + `ollama pull qwen2.5:7b`; edit the MCP entry's `--llm-base-url` / `--llm-model` / `--max-concurrency` in `.omp/mcp.json` accordingly. `SETR_LLM_API_KEY` only supplies the key — it does NOT switch providers. Timeout for the server is `300000` ms.
- Tester agent: **`.omp/agents/setr-tester.md`** (omp) and `~/.config/opencode/profiles/ws/agents/setr-tester.md` (opencode) are kept in sync. Both are isolated blank end-user agents.

## Running a real-case test

1. Start the harness:
   - **omp**: `omp` in `/home/naromil/Projects/tree-rag` (auto-loads `.omp/mcp.json`, `.omp/agents/setr-tester.md`, and this skill from `.omp/skills/setr-real-case-testing/SKILL.md`). Alternative: `omp --cwd /home/naromil/Projects/tree-rag`.
   - **opencode** (legacy): `opencode -p ws`.
2. The build agent organizes the test, writes the task prompts, and dispatches the `setr-tester` subagent; it does NOT run the setr tools itself. The tester executes every step: extract, store, build, retrieve, maintain, snapshot (`setr-inspect`), reset (`setr_reset`).
3. Per-round reset — tester-invoked, like the `setr-inspect` probe: the tester calls `setr_reset` at the start of each round, no harness restart needed even though the MCP server holds the db open. Pass `archive_path` (e.g. `build-1.db`) to snapshot the previous round's db for side-by-side comparison. The handler returns isError only for filesystem-safe misuse (blank/conflicting archive destination, no clobber); once those pass, the ack is "reset queued" and the WORKER performs the archive and the destructive reset asynchronously, including the db-dependent guards (read-only store, WAL-mode db) — those rejections surface in the worker log, not as tool errors. The archive copy happens before any destructive step, so a copy failure destroys nothing. Success texts: `reset complete: tree cleared (was nodes=N leaves=L root=R) archived=<dest> store is empty (0 nodes, loss_baseline=1.000000, fidelity_baseline=1.000000)` (`archived=<dest>` only when `archive_path` was passed) or `reset complete: tree cleared ... store is empty ...` when no archive.
4. Suggested per-round loop: `setr_reset` (with `archive_path` when comparing rounds) → `setr_stats` (confirm store empty) → build/insert → `setr_stats` → `setr-inspect` snapshot → `setr_retrieve` → `setr_trigger_maintain` → compare across rounds.
5. Task prompts (composed by the build agent):
   - **Extract**: `e2e/prompts/extract.md` → atomic assertions from `test_doc.txt` (prompts/extract.md: never merge multiple facts into one sentence / never add inference; ADR-0004: one single-sentence atomic assertion, optimistically ≤30 words (no hard maximum), self-contained).
   - **Store**: composed instruction — insert each assertion via `setr_insert`, confirm with `setr_stats` (no dedicated prompt file).
   - **Build**: `setr_build` (needs the LLM; requires ≥2 assertions).
   - **Retrieve**: answer a question via `setr_retrieve`, quoting retrieved assertions.
   - **Maintain**: `setr_trigger_maintain`, then `setr_stats` again.
6. Read-only snapshot any time: `build/apps/inspect/setr-inspect --db e2e/setr.db --json` (flags are exclusive: `--node` ⊥ `--flat`/`--top-*`, `--json` ⊥ `--flat`, `--top-*` ⊥ `--json`/`--flat`). In omp the tester runs this via the `bash` tool; in opencode the tester had a dedicated bash allowlist for it.

## Pitfalls

- Config changes to `.omp/mcp.json` (MCP entry) and `.omp/agents/setr-tester.md` take effect after an omp restart or `/mcp reload` (for MCP) / `/agents reload` or restart (for the agent). Opencode equivalents require `opencode` restart. Skill file changes (this file) require a session restart in both harnesses (skills are loaded at session start).
- The `setr-tester` agent is deliberately isolated: only `read`, `glob`, `grep`, `bash` (for `setr-inspect`), and `mcp__setr_*` tools are allowed. In omp this is enforced by the agent's `tools:` allowlist in `.omp/agents/setr-tester.md`; in opencode it was a `*: deny` catch-all. Do not rely on the tester reading this skill or repo docs — it only executes the task prompt it is given.
- The tester's agent entry does not carry custom instructions; the system prompt is only the file content. Its ground rule ("the user's message is your ONLY instruction") is the isolation boundary.
- Don't benchmark or stress-test through the tester — it's an end-user simulation, not a load harness.

## Migration notes (opencode → omp)

- **MCP**: `~/.config/opencode/profiles/ws/opencode.jsonc` `mcp.setr` → `.omp/mcp.json` `mcpServers.setr` (priority 100, project-level; command/args/timeout identical, `type: stdio` inferred from `command`). Opencode used `type: local` + `command` array; omp uses `command` string + `args` array.
- **Agent**: `~/.config/opencode/profiles/ws/agents/setr-tester.md` → `.omp/agents/setr-tester.md` (tools: `read`/`glob`/`grep`/`bash`/`mcp__setr_*`; deny-by-default via explicit allowlist rather than `*: deny`).
- **Skill**: `~/.config/opencode/profiles/ws/skills/setr-real-case-testing/SKILL.md` → `.omp/skills/setr-real-case-testing/SKILL.md` (this file).
