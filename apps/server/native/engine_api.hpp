#pragma once

// The engine's extern-C surface, loaded by the TS app via bun:ffi
// (apps/server/src/mcp/engine.ts). Thread-compatible: the host drives every
// call from one thread; no internal locking spans calls. All result strings are
// malloc'd and must be released with setr_engine_free.
extern "C" {
// Creates the engine from a JSON config document (schema below) and returns a
// malloc'd JSON result:
//   {"ok": true, "handle": "<uintptr as decimal>", "warnings": [<string>]}
//   {"ok": false, "error": "<detail>"}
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
//   {"ok": false, "kind": "internal"}                     (any other failure)
char *setr_engine_call(void *handle, const char *op, const char *args_json) noexcept;

// Stops the maintenance worker and destroys the handle (idempotent per handle;
// safe to call with a null handle).
void setr_engine_destroy(void *handle) noexcept;

// Releases a malloc'd result string returned by create/call.
void setr_engine_free(void *p) noexcept;
}
