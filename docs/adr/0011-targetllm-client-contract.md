# ADR-0011: TargetLLM Client Contract — OpenAI-Compatible Wire Format, Bounded Retry, Construct-Once Lifecycle

**Status:** Accepted
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0007 Decision 8's open client details (how the abstract TargetLLM is implemented for cloud AND local models).

## Context

ADR-0007 Decision 8 locked the TargetLLM abstract interface (I1: one generic `complete(const ChatParams&) const`; M1: roles expressed as prompt templates) and TL-1: a local OpenAI-compatible REST client — the model runs out-of-process (llama-server / Ollama / vLLM), and one client implementation covers both cloud and local endpoints via base-URL configuration. This ADR locks the concrete client contract implemented in slice 4a: wire format, retry policy, configuration surface, and lifecycle.

## Decisions

### 1. Wire format — OpenAI chat-completions shape

`ChatMessage{role, content}` (system/user/assistant), `ChatParams{messages, temperature}`, `ChatResult{content, reasoning{}}` map 1:1 onto the OpenAI chat-completions JSON body. The client POSTs `{model?, messages, temperature}` to `{base_url}/chat/completions` — `model` is omitted when empty (the endpoint's default model then applies) — and parses `choices[0].message.content` at a single boundary (descriptive std::runtime_error on malformed JSON or missing content). Transport is libcurl 8.21.0 with nlohmann_json 3.12.0 — both system packages linked via pkg-config, following the repo's system-packages-at-the-boundary pattern (SQLite in store, ONNX Runtime in embed).

**No wire `max_tokens`.** The client NEVER sends a hard length cap to the endpoint — the request body is exactly `{model, messages, temperature}`. The length constraint is a SOFT ask in the prompt plus the ALGORITHM's own truncation (E4, ADR-0012 §2), never a wire limit. Thinking (`reasoning_content`) is unbounded and never counted, which is what makes "thinking does not count towards the budget" true by construction: the wire never truncates, so the endpoint always returns a complete answer.

**Optional `reasoning` capture.** `ChatResult` also captures the reasoning model's `choices[0].message.reasoning_content` into an OPTIONAL `reasoning{}` field at the same boundary. Missing or non-string `reasoning_content` leaves it empty and never throws; `content` present-and-a-string remains the sole wire requirement (malformed JSON or missing content still throws immediately). `reasoning` is captured for wire fidelity and diagnostics only — summaries never use it (`content` is the sole summary source; thinking is not a draft). The blank-content retry mechanism lives in ADR-0012 §3 (Determinism and the wire contract).

### 2. Configuration surface

- `base_url` is REQUIRED with no default — the single field that makes one client cover local (`http://localhost:8080/v1`) and cloud (`https://api.openai.com/v1`).
- `api_key` defaults empty; the `Authorization: Bearer <key>` header is sent ONLY when non-empty (local/Ollama servers need no auth).
- `model` defaults empty → the field is omitted and the endpoint's default model is used.
- `timeout_s` is a constructor parameter (seconds, default `kDefaultLlmTimeoutS` = 600, `libs/maintain/include/setr/maintain/openai_compatible_llm.hpp`) — one knob, one source of truth, shared by the constructor default and the app default. `apps/mcp-server` exposes it as `--llm-timeout <seconds>`: a positive integer (0/negative/non-numeric/out-of-long-range → usage error, `--llm-timeout ""` included); absent → 600. Single-argument construction sites (e.g. `apps/benchmark`) inherit the 600s default with no override knob — intentional per the flag decision: the knob exists only at the server boundary. The wire remains `CURLOPT_TIMEOUT_MS = timeout_s * 1000`.
- `max_retries` = 3 with backoff 250/500/1000ms.

**The transport timeout is a WALL-CLOCK bound, never a size bound.** It bounds how long one request may take (whole request: connect + send + receive), not how many tokens the endpoint may emit. The no-wire-`max_tokens` contract stands untouched — the body is still exactly `{model, messages, temperature}`, and the ALGORITHM (E4 at M, ADR-0012 §2 and its amendments) remains the sole size truncator. A slow response is a retried/eventually-throwing transport failure, never a truncation. A `timeout_s < 1` throws `std::invalid_argument` at construction (CURLOPT_TIMEOUT_MS 0 would silently mean "never time out").

*Motivation for the 600s default:* a rebuild aborted atomically server-side because the hardcoded 60s bound could be exceeded by a large subtree-summary generation on an unbounded-reasoning model (deepseek-v4-flash, no wire cap): 3 retries ≈ 180s wall, then `complete()` throws and `build_tree` fails into an empty store. The 600s default widens the wall-clock envelope for large generations; the flag lets an operator tighten it per deployment.

### 3. Retry policy — bounded, transient-only (E2)

Retry ONLY on transient failures: `CURLE_COULDNT_CONNECT`, `CURLE_OPERATION_TIMEDOUT`, and HTTP 5xx. HTTP 4xx and malformed JSON throw immediately (permanent). `CURLE_OPERATION_TIMEDOUT` remains transient: bounded retries (`max_retries` attempts, backoff 250/500/1000ms) apply exactly as before, and only retry exhaustion throws. After the bounded retries, callers see a single success-or-throw contract — the RC4 state machine and the summarizer need no retry logic of their own. A rich error taxonomy is deferred until a caller genuinely needs it.

### 4. Lifecycle — construct once per maintenance pass

One `OpenAiCompatibleLlm` instance is constructed per maintenance pass (the 5-minute LLM pass) and reused across all subtree operations, keeping the libcurl handle alive for connection reuse. Fresh-per-call construction is rejected (loses connection reuse; latency is irrelevant on the maintenance path).

### 5. Streaming is deferred

`complete()` is non-streaming in v0. A streaming variant can be added later as an optional method without changing the existing contract.

## Consequences

1. One client covers cloud and local models; adding a cloud vendor with a different wire shape (e.g. Anthropic) is an adapter behind the same abstract interface.
2. The bounded-retry contract makes all maintenance callers simple and deterministic.
3. The client is tested against an in-process POSIX-socket TCP mock server (8 tests: golden request shape, auth/omitted-model variants, 4xx no-retry, 5xx retry-then-success, retry exhaustion, malformed JSON, connection-refused retry) — no external network in ctest.
4. Timeouts and retries protect the maintenance pass against a dead or slow model server without blocking the 5-minute cadence indefinitely.

## Amendment 2026-09-10 — path map (ADR-0026 merge)

`apps/mcp-server` no longer exists; its `--llm-timeout <seconds>` flag and its env-first `SETR_LLM_API_KEY` handling now live in the merged app — the flag grammar in `apps/server/src/cli.ts`, the client construction and env read in `apps/server/native/engine_api.cpp`. The contract itself is unchanged: `timeout_s` remains a constructor parameter (`kDefaultLlmTimeoutS` = 600 in `libs/maintain/include/setr/maintain/openai_compatible_llm.hpp`), the body is still `{model, messages, temperature}`, and the timeout is still a wall-clock bound rather than a size bound.
