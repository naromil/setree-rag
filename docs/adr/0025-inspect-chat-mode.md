# ADR-0025: Inspect chat mode — AI chat with agentic MCP access in setr-inspect

**Status:** Accepted — amended 2026-09-08 (CLI chat is explicit opt-in; see Decision 1), 2026-09-10 (default role is the stdio MCP server)
**Date:** 2026-09-07
**Source:** The chat modules in apps/inspect/src/chat/ (config.ts, guardrails.ts, mcp_client.ts, agent.ts, chat_cli.ts), their tests, and the mcp_echo_server.ts wire fixture.

## Context

setr-inspect is the read-only diagnostics app (ADR-0016): text formatters plus a loopback web UI, never a write path. Chat mode adds an AI chat with agentic MCP tool access in both CLI and host mode, changing the read-only picture in exactly one spot: the chat drives a spawned `setr-mcp-server`, whose tools (`insert`, `build`, `reset`, `setr_switch`) mutate the store the inspector views read. In host mode the UI gains a Chat tab (07): transcript, composer, Stop/Reset, manual tool runner, Settings sub-panel.

The agent loop (wire call, tool-call protocol, session loop) lives client-side in the inspect app, not in libs — app-layer wiring per ADR-0007; libs/mcp stays protocol-pure. The chat's LLM config is deliberately separate from the server's `SETR_CONFIG` world: it has its own file and `SETR_INSPECT_CONFIG`. Chat history is memory-only, never persisted anywhere; reset is the escape hatch, and the host re-serves the transcript so a page reload keeps the visible session. Appending manual tool runs to the agent-visible history was a deliberate user decision.

## Decisions

### 1. Config and interactive setup

Resolution order: `--chat <path>`, then `SETR_INSPECT_CONFIG` (a non-empty value counts as given; empty = not given, mirroring `SETR_CONFIG`), then the designated default `apps/inspect/chat.config.json` (gitignored, written mode 0600), used only when neither flag nor env is set and the file exists. The schema is strict — unknown keys fail:

| Key | Required | Default | Constraint |
| --- | --- | --- | --- |
| `chat.base_url` | yes | — | OpenAI-compatible endpoint base |
| `chat.model` | no | — | model id sent when set |
| `chat.api_key` | no | — | env fallback `SETR_INSPECT_LLM_API_KEY` |
| `chat.temperature` | no | 0.0 | [0, 2] |
| `chat.max_tokens` | no | 2048 | ≥ 1 |
| `chat.context_window` | no | 32768 | ≥ 256 |
| `chat.timeout_s` | no | 600 | ≥ 1 |
| `chat.system_prompt` | no | — | sent with every request |
| `mcp.command` | yes | — | spawned server binary |
| `mcp.args` | yes | — | argv array |
| `mcp.init_timeout_s` | no | 120 | initialize handshake bound |

Config is edited interactively from the CLI REPL `/config` command and the web Chat-tab Settings form (`GET /api/chat/config` returns the config with api_key masked as `********`; `POST /api/chat/config` validates and saves). The masked key never round-trips: a blank or `********` api_key on save keeps the existing key. `--chat` conflicts with the inspector formatting flags (`--node`/`--flat`/`--json`/`--full-vectors`/`--top-*`/`--truncate`) and is allowed with `host`.

> **Amendment (2026-09-08):** CLI chat is now explicit opt-in via `--chat [path]` — the flag takes an OPTIONAL config path, so a bare `--chat` walks the unchanged resolution chain (`SETR_INSPECT_CONFIG` non-empty → default `apps/inspect/chat.config.json` when it exists → interactive setup editor that saves the default path mode 0600). Flag-free runs (and an explicit `--truncate 60`) are the one-shot inspector, never the REPL; the earlier implicit-chat entry — a flag-free run or `truncate === 60` routed into the REPL — is removed. Conflict rules now key on the `--chat` flag itself, so the valued and bare forms are rejected identically (the only parser error removed was `missing value for --chat`). Host-mode Chat-tab enablement is unchanged: it stays driven by the config resolution chain. The chat REPL gains `/exit` (alias of `/quit`/`/q`), `/help`, and `/tool <name>` schema-print parity with the web Chat tab (no json-args prints the tool descriptor's input schema instead of running with `{}`).

`--db` stays required in all modes and the chat REPL accepts-and-ignores it — the chat talks to the store the MCP server opens from its own config args (documented wart).

### 2. LLM guardrails

`chat.max_tokens` is sent on the chat wire as the output bound — deliberately NOT the ADR-0011 summarizer rule, which never sends max_tokens because the algorithm chain (E4) truncates sizes there; the chat has no such chain. `chat.context_window` bounds the sent history via `fitHistoryToWindow`: a chars/4 token estimate (`estimateTokens`, port of `setr::core::estimate_tokens`), oldest-first whole-message drop, and a single-oversized-message hard truncate (port of the summarizer's `hard_truncate` boundary cut from libs/maintain/src/summarize_draft.cpp, reserving 256 framing tokens like `kContextFramingOverheadTokens`), following the `context_window` precedent of ADR-0017 §8. Only the wire view is fitted; the in-memory history is never mutated.

### 3. One shared lazy-spawned mcp-server per session

One `setr-mcp-server` process per chat session, lazy-spawned on first tool use over stdio JSON-RPC (`mcp.init_timeout_s` bounds the initialize handshake) and shared by the agent and the manual tool runner. All 7 registered tools (`retrieve`, `trigger_maintain`, `insert`, `build`, `stats`, `reset`, `setr_switch`) are reachable by both — no allowlist; the mcp-server itself gates the LLM-requiring tools (`kTargetLlmNotConfigured` when booted without `--llm-base-url`). A config save (`reconfigure`) closes the process and lazily re-spawns it on next use; an in-flight turn aborts with a `chat reconfigured` event.

### 4. Text-embedded tool protocol

Tool calls travel as a fenced ` ```tool_call ` JSON block (closing fence ` ``` `) embedded in the assistant text — endpoint-agnostic, no native function-calling dependency, matching the repo's text-only TargetLLM precedent. A turn runs at most 8 tool rounds (`kMaxToolRounds = 8`). When the block fails to parse, the raw text is surfaced as the assistant reply and the turn ends — no automatic feedback retry in v0.

### 5. Wire rules

The LLM wire is OpenAI-compatible `POST {base_url}/chat/completions` via fetch: body `{model?, messages, temperature, max_tokens}`, `Authorization: Bearer` only when a key is set, no streaming, temperature defaulting to 0.0, and NO automatic retry — a documented divergence from `OpenAiCompatibleLlm`'s bounded retry (ADR-0011); chat errors surface as events instead.

### 6. Manual tool runner semantics

The manual runner (CLI `/tool`, web tool-runner sub-panel) executes one MCP tool directly through the shared session process. A manual run is appended to the agent-visible history as a user-role message `[manual tool run <name>]\n<content>` (user-locked choice), so the agent sees it on its next turn. An unknown tool is not a wire error: the host answers 200 with an error-kind event, the CLI with an error event.

### 7. History memory-only

Chat history lives in memory and is never persisted anywhere; `reset` (CLI `/reset`, web Reset button) clears transcript and history. The host re-serves the transcript (`GET /api/chat/transcript`) so a page reload keeps the visible session. Host routes extend the ADR-0016 loopback contract (ADR-0016 itself stays untouched): `GET /api/chat/status` (always 200; `{configured: false}` when unconfigured), `GET /api/chat/transcript`, `GET /api/chat/config` (masked), `POST /api/chat/turn` `{text}`, `POST /api/chat/reset`, `POST /api/chat/stop`, `POST /api/chat/tool` `{name, arguments}`, `POST /api/chat/config`. When chat is unconfigured, chat routes answer 404 `{error: "chat is not configured"}` (status stays 200); 400s are pinned: `invalid JSON body`, `missing text`, `missing name`, `arguments must be a JSON object`.

## Consequences

1. **The chat is NOT read-only although inspect stays read-only.** `insert`, `build`, `reset`, and `setr_switch` are reachable from both the agent and the manual runner; a `reset` or `setr_switch` swaps the DB under open inspector views — Reload re-reads. Booting the spawned mcp-server without `--llm-base-url` keeps `build`/`trigger_maintain` disabled if undesired.
2. **The chars/4 estimate is an approximation, never a tokenizer.** Guardrails bound the wire view only; the in-memory history is never rewritten. History is also lost when the process exits — accepted; reset is the in-session escape hatch.
3. **No library surface change.** The agent loop, guardrails, and MCP client are app-layer code; libs/mcp and the server's `SETR_CONFIG` config are untouched.
4. **Errors are user-visible events, not retries.** A failed wire call or aborted turn surfaces in the transcript; nothing is silently re-sent.

Cross-refs: ADR-0016 (host contract extended here), ADR-0007 (app-layer wiring), ADR-0011 (max_tokens scope, retry divergence), ADR-0017 §8 (context_window precedent).

## Amendment 2026-09-09 — in-process engine, no spawned server (ADR-0026)

The chat no longer spawns a `setr-mcp-server` child. The C++ server binary is deleted and its wiring re-homed into the engine shared lib (`apps/server/native/libsetr-engine.so`), embedded in-process via `bun:ffi` (ADR-0026); the chat session drives it through the structural `ChatClient` seam (`EngineClient`). Decisions 3, 6, and 7 above change mechanics, not contracts:

- Decision 3 (one shared server per session) becomes: one `EngineClient` per host/session; `start()` dlopens the engine lib (paths: `SETR_ENGINE_LIB` → `build-release/` → `build/` under apps/server/native; Debug-tree libs are ASan-instrumented and unsupported under bun even with `LD_PRELOAD` — ADR-0026 §8). The engine CREATE is lazy on the first tool CALL (`/tools`, `/tool <name>` schema prints, and web status list the static registry without booting it; `connected` = engine created). `reconfigure` updates the engine config and always closes (destroy) the engine; the client object survives.
- Decision 1's config schema changes: the `mcp` object now carries the ENGINE option fields (model/vocab/llm_base_url/llm_model/llm_timeout_s/beta/tau/default_budget/max_concurrency/context_window — all optional); `mcp.command`/`mcp.args`/`mcp.init_timeout_s` are retired and fail the load as unknown keys. Completeness is `chat.base_url` only (`config incomplete: chat.base_url is required`); the field editor/settings form gained the engine fields (leave empty → CLI flags/defaults).
- The env names are `SETR_SERVER_CONFIG` / `SETR_SERVER_LLM_API_KEY` (the `SETR_INSPECT_*` names are gone); the default config path is `apps/server/chat.config.json`.
- The db wart is gone: the engine's db is always the app's `--db`.
- Error texts on the chat surfaces are unchanged: tool failures still render `mcp: tool call failed: <message>`; new load/create failures render `mcp: cannot load engine library (tried: <paths>): <detail>` and `mcp: engine failed to start: <detail>`.
- Consequences 3 changes: the agent loop and guardrails remain app-layer; the spawned-client modules (mcp_client.ts, the echo-server fixture) were deleted and the protocol coverage now lives server-side in the bun suite (ADR-0026 §Consequences 2).

## Amendment 2026-09-10 — `--chat` against a default-MCP app

The app's default role is now the stdio MCP server and the one-shot inspector moved behind the `inspect` positional (ADR-0026, amended 2026-09-10). The 2026-09-08 amendment's "flag-free runs (and an explicit `--truncate 60`) are the one-shot inspector" therefore no longer holds: a flag-free run is the MCP server, and the formatting flags (`--node`/`--flat`/`--json`/`--full-vectors`/`--top-loss`/`--top-fidelity`/`--top-faithfulness`/`--truncate`) are inspect-only — without the positional they are a usage error (`option <flag> requires inspect mode`). `--chat` keeps its opt-in semantics and its exclusivity with the formatting flags, and is now also exclusive with the `inspect` positional and with the `mcp` role. Everything else here (config resolution, the REPL, guardrails, the in-process engine) is unchanged.

## Clarification 2026-09-10 — path map (ADR-0026 merge)

The `Source:` line and Decision 2's resolution chain name the pre-merge app. Current locations:

| Named in the text above | Actual current path |
| --- | --- |
| `apps/inspect/src/chat/{config,guardrails,agent,chat_cli}.ts` | `apps/server/src/chat/{config,guardrails,agent}.ts` + `apps/server/src/chat_cli.ts` |
| `apps/inspect/src/chat/mcp_client.ts` | **deleted** — the chat drives the in-process engine through the `ChatClient` seam (`EngineClient` in `apps/server/src/engine/client.ts`) |
| `SETR_INSPECT_CONFIG` | `SETR_SERVER_CONFIG` |
| default `apps/inspect/chat.config.json` | `apps/server/chat.config.json` |
| `mcp.command`/`mcp.args`/`mcp.init_timeout_s` | retired — the `mcp` object now carries the engine option fields (`model`/`vocab`/`llm_base_url`/`llm_model`/`llm_timeout_s`/`beta`/`tau`/`default_budget`/`max_concurrency`/`context_window`) |

The chat *contract* is unchanged: opt-in `--chat [path]`, one tool-using agent loop, a manual tool runner, memory-only history with `reset` as the escape hatch, and the config's strict unknown-key rejection.
