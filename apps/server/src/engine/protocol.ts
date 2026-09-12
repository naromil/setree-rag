// The wire types between the main thread and the maintenance worker
// (src/engine/worker.ts). EngineCallResult mirrors the engine's call result
// document (apps/server/native/engine_api.cpp): `payload` is always present on
// the wire and carries the maintenance_run report ({applied, mutated,
// maintain, pass, messages, failures}). The run's two line channels are
// separate because the host renders them at different severities — `messages`
// is the PROGRESS/SUCCESS channel (the applied-mutation lines: "inserted: …",
// "build complete: …", "reset complete: …") and `failures` is the DIAGNOSTIC
// channel (the per-mutation and pass catch-path lines: "maintenance: insert
// failed: …", "maintenance pass failed: …"), always present and empty when
// nothing failed. Only `maintenance_run` populates them; the seven interaction
// ops carry an empty payload.

export type EngineCallResult =
    | { ok: true; content: string; isError: boolean; payload: Record<string, unknown> }
    | { ok: false; kind: "handler" | "internal"; text?: string };

export type WorkerRequest =
    | { id: number; kind: "bind"; libPaths: string[]; handle: string } // handle = decimal uintptr
    | { id: number; kind: "run" }
    | { id: number; kind: "stop" };

export type WorkerResponse =
    { id: number; ok: true; result?: EngineCallResult } | { id: number; ok: false; error: string };
