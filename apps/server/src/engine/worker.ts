// The maintenance pass executor: a Bun Worker that borrows the main thread's
// engine handle for the ONE long engine op (maintenance_run). bun:ffi calls are
// synchronous on the calling JS thread (ADR-0026 §2), so the pass must run off
// the interaction thread while reads, enqueues and guards stay on the main one.
//
// The worker owns no engine lifecycle: it never creates and never destroys the
// engine. The main thread (src/engine/client.ts) creates the handle, keeps
// ownership, and destroys it after the stop reply; requests are posted in
// order, so an in-flight run is settled before stop is processed.
//
// This module is also the app's FFI adapter: openEngineLib/openFirstEngineLib
// are the only dlopen sites (the main thread imports them for the interaction
// handle). The worker entry below installs itself only off the main thread, so
// importing the adapter spawns nothing.

import { CString, dlopen } from "bun:ffi";

import type { EngineCallResult, WorkerRequest, WorkerResponse } from "./protocol.ts";

export type EngineLibSymbols = {
    // Each method returns the malloc'd JSON result text (already cloned and
    // freed); `handle` is the engine pointer as a bigint — the C++ side hands
    // it back as decimal text and a uintptr need not fit in a double.
    setrEngineCreate(configJson: string): string;
    setrEngineCall(handle: bigint, op: string, argsJson: string): string;
    setrEngineDestroy(handle: bigint): void;
};

// The real dlopen adapter. Pointer string args must be passed as null-terminated
// byte buffers (Bun does not convert JS strings to pointers); the buffers stay
// alive for the synchronous call.
function toCString(text: string): Uint8Array {
    return new TextEncoder().encode(text + "\0");
}

/** A result pointer that never arrived: the engine could not allocate one. */
export const kNullResultPointerMessage = "engine returned a null result pointer";

export function openEngineLib(path: string): EngineLibSymbols {
    type RawSymbols = {
        setr_engine_create: (configJson: unknown) => unknown;
        setr_engine_call: (handle: unknown, op: unknown, argsJson: unknown) => unknown;
        setr_engine_destroy: (handle: unknown) => void;
        setr_engine_free: (ptr: unknown) => void;
    };
    const opened = dlopen(path, {
        setr_engine_create: { args: ["ptr"], returns: "ptr" },
        // The handle slot is declared u64, NOT ptr: bun:ffi refuses a bigint
        // for a "ptr" argument ("Unable to convert <n> to a pointer") and a
        // Number would silently round a uintptr above 2^53. An integer in the
        // pointer's argument register is ABI-identical on the platforms this
        // lib ships for, and the full 64 bits stay exact.
        setr_engine_call: { args: ["u64", "ptr", "ptr"], returns: "ptr" },
        setr_engine_destroy: { args: ["u64"], returns: "void" },
        setr_engine_free: { args: ["ptr"], returns: "void" },
        // Boundary cast: bun:ffi's generic symbol typing cannot express the
        // extern-C signatures above; the object shape is fixed by dlopen.
    }) as unknown as { symbols: RawSymbols };
    const symbols = opened.symbols;
    // Clones the malloc'd C string and hands the buffer back to the engine.
    // A null return (allocation failure inside the engine) is a transport
    // failure, NOT an empty response — reading it would silently yield "".
    const takeString = (raw: unknown): string => {
        if (raw === null || raw === undefined || raw === 0 || raw === 0n) {
            throw new Error(kNullResultPointerMessage);
        }
        const text = new CString(raw as number).toString();
        symbols.setr_engine_free(raw);
        return text;
    };
    return {
        setrEngineCreate(configJson: string): string {
            return takeString(symbols.setr_engine_create(toCString(configJson)));
        },
        setrEngineCall(handle: bigint, op: string, argsJson: string): string {
            return takeString(symbols.setr_engine_call(handle, toCString(op), toCString(argsJson)));
        },
        setrEngineDestroy(handle: bigint): void {
            symbols.setr_engine_destroy(handle);
        },
    };
}

// dlopens the first working candidate. The total-failure text is the main
// thread's `cannot load engine library` line, so both the interaction handle
// and the worker report a load failure with the same wording.
export function openFirstEngineLib(
    libPaths: string[],
    open: (path: string) => EngineLibSymbols = openEngineLib,
): EngineLibSymbols {
    let detail = "unknown error";
    let cause: unknown;
    for (const path of libPaths) {
        try {
            return open(path);
        } catch (err) {
            detail = err instanceof Error ? err.message : String(err);
            cause = err;
        }
    }
    throw new Error(`mcp: cannot load engine library (tried: ${libPaths.join(", ")}): ${detail}`, {
        cause,
    });
}

// --- the worker entry -------------------------------------------------------

declare const self: Worker;

// Bound by `bind`: the borrowed symbols and the main thread's handle. Both are
// cleared by `stop`; nothing else touches them. The type is narrowed to the one
// symbol this thread may call, so a create/destroy added here is a compile
// error rather than a lifecycle bug.
let lib: Pick<EngineLibSymbols, "setrEngineCall"> | null = null;
let handle: bigint | null = null;

type WorkerReply = { ok: true; result?: EngineCallResult } | { ok: false; error: string };

// Maps one request to its reply; `exit` marks the reply that must be posted
// before the process ends (the stop ack).
function dispatch(message: WorkerRequest): { reply: WorkerReply; exit?: boolean } {
    switch (message.kind) {
        case "bind": {
            lib = openFirstEngineLib(message.libPaths);
            handle = BigInt(message.handle);
            return { reply: { ok: true } };
        }
        case "run": {
            if (lib === null || handle === null) {
                return { reply: { ok: false, error: "mcp: engine worker is not bound" } };
            }
            const text = lib.setrEngineCall(handle, "maintenance_run", "{}");
            let result: EngineCallResult;
            try {
                result = JSON.parse(text) as EngineCallResult;
            } catch {
                return { reply: { ok: false, error: "engine call returned invalid JSON" } };
            }
            if (result.ok) {
                // The wire always carries payload; default it here so the main
                // thread never has to.
                return {
                    reply: { ok: true, result: { ...result, payload: result.payload ?? {} } },
                };
            }
            if (result.kind === "internal") {
                return {
                    reply: {
                        ok: false,
                        error: "engine maintenance_run reported an internal error",
                    },
                };
            }
            return { reply: { ok: true, result } };
        }
        case "stop": {
            lib = null;
            handle = null;
            return { reply: { ok: true }, exit: true };
        }
    }
}

if (!Bun.isMainThread) {
    self.onmessage = (event: MessageEvent) => {
        const message = event.data as WorkerRequest;
        let outcome: { reply: WorkerReply; exit?: boolean };
        try {
            outcome = dispatch(message);
        } catch (err) {
            // A failing op (or a malformed result) is a response, never a
            // worker error event: the main thread maps everything through the
            // reply it is waiting on.
            outcome = {
                reply: { ok: false, error: err instanceof Error ? err.message : String(err) },
            };
        }
        let response: WorkerResponse;
        if (outcome.reply.ok) {
            response =
                outcome.reply.result === undefined
                    ? { id: message.id, ok: true }
                    : { id: message.id, ok: true, result: outcome.reply.result };
        } else {
            response = { id: message.id, ok: false, error: outcome.reply.error };
        }
        self.postMessage(response);
        // The reply is posted; the ack above is what the client's stop awaits.
        if (outcome.exit === true) process.exit(0);
    };
}
