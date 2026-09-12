#pragma once

// The engine's extern-C surface, loaded by the TS app via bun:ffi
// (apps/server/src/engine). TWO THREADS, ONE HANDLE, FIXED DIVISION: the
// INTERACTION thread runs retrieve, stats, insert, build, reset,
// trigger_maintain and setr_switch — each is a snapshot load, an O(1) enqueue or
// a guard check, and none of them ever takes the writer-only mutex for its
// duration, so no interaction call can be stalled by a pass; the PASS thread
// runs maintenance_run only, at most one at a time (the writer-only mutex
// serializes it, and setr_switch refuses with a busy isError instead of waiting).
// The engine itself hosts no thread. Any further caller must respect the same
// division; concurrent interaction calls are still not supported.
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
// (ADR-0005 §5). It also loads the persisted oracle for the boot tree and
// publishes the initial reader snapshot.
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

// Calls one engine op with the tool `arguments` object as args_json — the
// interaction ops from the interaction thread, `maintenance_run` from the pass
// thread. Returns a malloc'd JSON result:
//   {"ok": true, "content": "<tool text>", "isError": true|false, "payload": {}}
//   {"ok": false, "kind": "handler", "text": "<what>"}   (allowlist throw)
//   {"ok": false, "kind": "internal"}                     (bad handle/op/args)
//   {"ok": false, "kind": "internal", "text": "<what>"}   (unexpected throw)
// `payload` carries the structured detail of the op that produced one (today
// only maintenance_run: the applied-mutation counts, the progress lines, the
// failure lines and the pass counters) and is an empty object otherwise. The
// progress line lies on `payload.messages` and the diagnostic line on
// `payload.failures`, so the host can print the first as progress and warn on
// the second.
// `content` carries arbitrary knowledge-base text, which is not guaranteed to be
// valid UTF-8 (source corpora contain mojibake). The result is serialized with
// invalid sequences replaced by U+FFFD rather than failing the call: valid UTF-8
// is passed through byte-identically, and a query is never turned into a server
// fault because one node's text is corrupt.
char *setr_engine_call(void *handle, const char *op, const char *args_json) noexcept;

// Destroys the handle and unregisters it. Idempotent per handle: a pointer that
// is null or no longer live (already destroyed, or never returned by
// setr_engine_create) is a no-op instead of a double free.
// PRECONDITION: no call may be in flight on the handle — in particular the host
// MUST have settled a maintenance_run issued from the pass thread before
// destroying (the TS client stops the pass worker first). Destroy does not wait
// for a pass: deleting a handle another thread is inside is a use-after-free the
// engine cannot detect.
void setr_engine_destroy(void *handle) noexcept;

// Releases a malloc'd result string returned by create/call. Null and the
// static allocation-failure fallback are both no-ops.
void setr_engine_free(void *p) noexcept;
}
