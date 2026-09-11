#pragma once

// The engine's extern-C surface, loaded by the TS app via bun:ffi
// (apps/server/src/mcp/engine.ts). Thread-compatible: the host drives every
// call from one thread — the ops' enqueue paths take no lock, so concurrent
// calls with the same handle are not supported; no internal locking spans calls.
// All result strings are malloc'd and must be released with setr_engine_free;
// create/call NEVER return null (an allocation failure yields a static
// internal-error document that setr_engine_free recognizes and ignores). If
// create cannot form its ok-result it destroys the engine instead of leaving it
// registered-but-unaddressable, so a failed create never leaks a handle.
extern "C" {
// Creates the engine from a JSON config document (schema below) and returns a
// malloc'd JSON result:
//   {"ok": true, "handle": "<uintptr as decimal>", "warnings": [<string>]}
//   {"ok": false, "error": "<detail>"}
// Create materializes the embedder fully (ONNX session + one warm-up inference),
// so no tool call ever pays a one-time model cost inside its own latency budget
// (ADR-0005 §5).
// config_json: {"config_file": "<path>"|"", "overrides": {db_path: string,
//   model_path?, vocab_path?, llm_base_url?, llm_model?, llm_api_key?,
//   llm_timeout_s?: int, beta?: number, tau?: number, default_budget?: int,
//   max_concurrency?: int, context_window?: int}} — db_path is REQUIRED (the
//   app always boots with --db; its absence fails create with "engine config:
//   missing db_path"); every other override key is optional, and ""/absent =
//   not given. No stderr output on success or failure.
// All four entry points are noexcept: every failure inside returns the
// ok:false shape (or is swallowed, for destroy) — no exception crosses the
// extern-C boundary.
char *setr_engine_create(const char *config_json) noexcept;

// Calls one engine op with the tool `arguments` object as args_json. Returns a
// malloc'd JSON result:
//   {"ok": true, "content": "<tool text>", "isError": true|false}
//   {"ok": false, "kind": "handler", "text": "<what>"}   (allowlist throw)
//   {"ok": false, "kind": "internal"}                     (bad handle/op/args)
//   {"ok": false, "kind": "internal", "text": "<what>"}   (unexpected throw)
// `content` carries arbitrary knowledge-base text, which is not guaranteed to be
// valid UTF-8 (source corpora contain mojibake). The result is serialized with
// invalid sequences replaced by U+FFFD rather than failing the call: valid UTF-8
// is passed through byte-identically, and a query is never turned into a server
// fault because one node's text is corrupt.
char *setr_engine_call(void *handle, const char *op, const char *args_json) noexcept;

// Stops the maintenance worker and destroys the handle. Idempotent per handle:
// a pointer that is null or no longer live (already destroyed, or never
// returned by setr_engine_create) is a no-op instead of a double free.
void setr_engine_destroy(void *handle) noexcept;

// Releases a malloc'd result string returned by create/call. Null and the
// static allocation-failure fallback are both no-ops.
void setr_engine_free(void *p) noexcept;
}
