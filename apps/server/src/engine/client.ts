// The embedded C++ engine client (ADR-0026): dlopens the engine shared lib
// (apps/server/native/libsetr-engine.{so,dylib,dll} — the build-release/ tree
// first, then build/; SETR_ENGINE_LIB overrides) via bun:ffi and drives the
// extern-C surface (setr_engine_create / _call / _destroy / _free — see
// engine_api.{hpp,cpp} in apps/server/native).
//
// Two threads, one handle (ADR-0027): the interaction ops (retrieve, stats, the
// four enqueue acks, setr_switch) are synchronous bun:ffi calls on the MAIN
// thread — reads serve the engine's published snapshot and the mutating ops
// only enqueue, so none of them waits for a pass. The maintenance pass is one
// long `maintenance_run` call executed by a Bun Worker (src/engine/worker.ts)
// that borrows this thread's handle; the cadence that decides when to run it is
// src/engine/drain.ts.
//
// All JSON passed in/out mirrors the C++ contract:
//   create:  {"config_file": "<path>"|"", "overrides": {...}} ->
//            {"ok":true,"handle":"<uintptr decimal>","warnings":[...]} | {"ok":false,"error":"<detail>"}
//   call:    {"ok":true,"content":"<text>","isError":bool,"payload":{...}} |
//            {"ok":false,"kind":"handler","text":"<what>"} | {"ok":false,"kind":"internal"}
//
// Testability: EngineClient never dlopens in bun tests — the loader is an
// injected seam (deps.openLib/libPaths) and the worker is an injected
// EngineWorkerLike; the pure logic (create-config precedence, result mapping,
// error texts, cadence) is unit-tested against fakes.

import type { EngineConfig } from "../chat/config.ts";
import { kTools, type McpTool } from "../mcp/registry.ts";
import type { ChatClient, McpCallResult, McpToolDescriptor, ToolResult } from "../mcp/types.ts";
import { runTool, ToolCallError, kInternalError, type ToolRunner } from "../mcp/protocol.ts";
import { createEngineConfig, resolveEngineLibPaths, type EngineCliOptions } from "./config.ts";
import { MaintenanceDriver, type DrainDeps, type PassReport } from "./drain.ts";
import type { EngineCallResult, WorkerRequest, WorkerResponse } from "./protocol.ts";
import { openEngineLib, openFirstEngineLib, type EngineLibSymbols } from "./worker.ts";

type EngineCreateResult =
    { ok: true; handle: string; warnings: string[] } | { ok: false; error: string };

function parseResult<T>(text: string, what: string): T {
    try {
        return JSON.parse(text) as T;
    } catch {
        // A broken lib response is an internal failure: create surfaces it as a
        // plain Error (chat event / mcp-role fatal text); call maps it to
        // -32603 in the runner.
        throw new Error(`engine ${what} returned invalid JSON`);
    }
}

// A payload string array (the engine's `messages`/`failures` channels) reduced
// to its string entries; a missing or non-array field reads as empty, so one
// malformed element cannot break a drain.
function stringLines(value: unknown): string[] {
    return Array.isArray(value)
        ? value.filter((line): line is string => typeof line === "string")
        : [];
}

// The worker request without its id, which request() assigns. Omit does not
// distribute over the pinned WorkerRequest union; this conditional does.
type WithoutId<T> = T extends { id: number } ? Omit<T, "id"> : never;
type WorkerRequestInput = WithoutId<WorkerRequest>;

interface PendingReply {
    resolve: (result: EngineCallResult | undefined) => void;
    reject: (error: Error) => void;
}

// The worker as the client uses it — the seam bun tests inject (the real one is
// a Bun Worker, default below).
export interface EngineWorkerLike {
    postMessage(message: unknown): void;
    addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
    addEventListener(type: "error", listener: (event: ErrorEvent) => void): void;
    terminate(): void;
}

function spawnEngineWorker(): EngineWorkerLike {
    return new Worker(new URL("./worker.ts", import.meta.url).href);
}

export interface EngineClientDeps {
    openLib?: (path: string) => EngineLibSymbols;
    libPaths?: string[];
    spawnWorker?: () => EngineWorkerLike;
    // Warning sink (stderr in production); injectable for tests.
    warn?: (line: string) => void;
    // The maintenance cadence's clock/timer seams (see drain.ts).
    schedule?: DrainDeps["schedule"];
    cancel?: DrainDeps["cancel"];
    now?: DrainDeps["now"];
}

// The ops whose acceptance means the engine queued a mutation — the same
// condition the deleted C++ worker derived from its queue.
const kMutatingToolNames: Record<string, true> = {
    insert: true,
    build: true,
    reset: true,
    trigger_maintain: true,
};

// In-process engine client: ChatClient for the chat session and ToolRunner for
// the protocol server (engineRunner). Lifecycle: start() dlopens (idempotent,
// single-flight); the engine CREATE and the maintenance worker both happen
// lazily (the mcp role forces the create at boot); close() stops the cadence,
// stops the worker, destroys the engine and resets so a later start() works
// again.
export class EngineClient implements ChatClient {
    private readonly cli: EngineCliOptions;
    private readonly openLib: (path: string) => EngineLibSymbols;
    private readonly libPaths: string[];
    private readonly warn: (line: string) => void;
    private readonly spawnWorker: () => EngineWorkerLike;
    private readonly driver: MaintenanceDriver;
    private readonly pendingReplies = new Map<number, PendingReply>();
    private engineCfg: EngineConfig | undefined;
    private lib: EngineLibSymbols | null = null;
    private startPromise: Promise<void> | null = null;
    private handle: bigint | null = null;
    private createPromise: Promise<bigint> | null = null;
    private worker: EngineWorkerLike | null = null;
    private workerBind: Promise<EngineWorkerLike> | null = null;
    private nextRequestId = 1;

    constructor(cli: EngineCliOptions, deps: EngineClientDeps = {}) {
        this.cli = cli;
        this.openLib = deps.openLib ?? openEngineLib;
        this.libPaths = deps.libPaths ?? resolveEngineLibPaths();
        this.warn = deps.warn ?? ((line: string) => process.stderr.write(line + "\n"));
        this.spawnWorker = deps.spawnWorker ?? spawnEngineWorker;
        this.driver = new MaintenanceDriver({
            runPass: () => this.runMaintenance(),
            warn: this.warn,
            schedule: deps.schedule,
            cancel: deps.cancel,
            now: deps.now,
        });
    }

    // Replaces the chat-config engine fields (file key `mcp`); undefined clears
    // them. CLI flags always win over these (see createEngineConfig).
    updateEngineConfig(cfg: EngineConfig | undefined): void {
        this.engineCfg = cfg;
    }

    /** dlopen'd engine: `connected` is true only once the engine exists. */
    get connected(): boolean {
        return this.handle !== null;
    }

    // dlopen only — idempotent, single-flight. The engine create happens
    // lazily inside the first tool call. A failed load must not wedge the
    // client: the cached promise is dropped so a later start() (e.g. after
    // close()) retries the load loop from scratch.
    start(): Promise<void> {
        if (this.startPromise === null) {
            const started = this.doStart();
            const wrapped = started.catch((err: unknown) => {
                if (this.startPromise === wrapped) this.startPromise = null;
                throw err;
            });
            this.startPromise = wrapped;
        }
        return this.startPromise;
    }

    private async doStart(): Promise<void> {
        if (this.lib !== null) return;
        this.lib = openFirstEngineLib(this.libPaths, this.openLib);
    }

    // Registry descriptors only — no dlopen, no engine create.
    async listTools(): Promise<McpToolDescriptor[]> {
        return kTools.map((tool: McpTool) => ({
            name: tool.name,
            description: tool.description,
            inputSchema: tool.inputSchema,
        }));
    }

    // Forces the lazy engine create (the mcp role's fail-fast boot; harmless
    // for chat — the create still happens once). Prints the engine warnings to
    // stderr as `setr-server: warning: <w>` lines.
    async create(): Promise<void> {
        await this.ensureEngine();
    }

    // Single-flight create; returns the engine handle. Any failure is cached
    // per create attempt only — a later call retries the create.
    private ensureEngine(): Promise<bigint> {
        if (this.handle !== null) return Promise.resolve(this.handle);
        if (this.createPromise === null) {
            this.createPromise = this.doCreate().finally(() => {
                this.createPromise = null;
            });
        }
        return this.createPromise;
    }

    private async doCreate(): Promise<bigint> {
        await this.start();
        const lib = this.lib;
        if (lib === null) throw new Error("mcp: engine library not loaded");
        let text: string;
        try {
            text = lib.setrEngineCreate(createEngineConfig(this.cli, this.engineCfg));
        } catch (err) {
            throw new Error(`mcp: engine failed to start: ${(err as Error).message}`, {
                cause: err,
            });
        }
        const result = parseResult<EngineCreateResult>(text, "create");
        if (!result.ok) {
            throw new Error(`mcp: engine failed to start: ${result.error}`);
        }
        for (const warning of result.warnings) {
            this.warn(`setr-server: warning: ${warning}`);
        }
        // The handle crosses the ABI as decimal text; keep it exact (a uintptr
        // above 2^53 would be truncated by Number). A malformed/absent handle
        // is the same class of failure as a non-JSON result — report it through
        // the create contract instead of leaking a raw SyntaxError/TypeError.
        let handle: bigint;
        try {
            handle = BigInt(result.handle);
        } catch {
            throw new Error(`mcp: engine failed to start: invalid handle ${result.handle}`);
        }
        this.handle = handle;
        return handle;
    }

    // The ToolRunner face (protocol server + runTool): validates nothing here —
    // runTool validated already. Engine results map: ok -> ToolResult;
    // kind "handler" -> isError ToolResult (C++ allowlist); kind "internal" ->
    // ToolCallError(-32603) (the protocol renders it as an Internal error).
    // An accepted mutation additionally arms the maintenance cadence.
    readonly engineRunner: ToolRunner = {
        callTool: (name: string, args: unknown): Promise<ToolResult> => {
            return this.runEngineTool(name, args);
        },
    };

    private async runEngineTool(name: string, args: unknown): Promise<ToolResult> {
        const handle = await this.ensureEngine();
        const lib = this.lib;
        if (lib === null) throw new Error("mcp: engine library not loaded");
        let text: string;
        try {
            text = lib.setrEngineCall(handle, name, JSON.stringify(args ?? {}));
        } catch {
            // A null result pointer (engine allocation failure) is an internal
            // failure on the tool path, like an unparseable result.
            throw new ToolCallError(kInternalError, "Internal error");
        }
        let result: EngineCallResult;
        try {
            result = parseResult<EngineCallResult>(text, "call");
        } catch {
            throw new ToolCallError(kInternalError, "Internal error");
        }
        if (!result.ok) {
            if (result.kind === "handler") {
                return { text: result.text ?? "", isError: true };
            }
            throw new ToolCallError(kInternalError, "Internal error");
        }
        if (!result.isError && kMutatingToolNames[name] === true) this.driver.noteMutation();
        return { text: result.content, isError: result.isError };
    }

    // The ChatClient face: shared dispatch through the registry + this client's
    // engine runner. ToolCallErrors escape wrapped in the old spawned-client
    // error text (`mcp: tool call failed: <message>` — byte parity).
    async callTool(name: string, args: unknown): Promise<McpCallResult> {
        try {
            const result = await runTool(kTools, this.engineRunner, name, args);
            return { content: result.text, isError: result.isError };
        } catch (err) {
            if (err instanceof ToolCallError) {
                throw new Error(`mcp: tool call failed: ${err.message}`, { cause: err });
            }
            throw err;
        }
    }

    // One maintenance_run on the worker thread, mapped to a PassReport. An
    // error reply rejects; the driver warns on the rejection.
    private async runMaintenance(): Promise<PassReport> {
        const worker = await this.bindWorker();
        const result = await this.request(worker, { kind: "run" });
        if (result === undefined) {
            throw new Error("engine worker returned no maintenance result");
        }
        if (!result.ok) {
            throw new Error(result.text ?? "engine maintenance_run failed");
        }
        // Both channels are untrusted JSON: keep only the string entries of each
        // array (a malformed element must not blow up the drain).
        return {
            messages: stringLines(result.payload["messages"]),
            failures: stringLines(result.payload["failures"]),
            mutated: result.payload["mutated"] === true,
        };
    }

    // Spawns and binds the worker once (lazily, on the first drain). A failed
    // bind drops the worker and clears the cached promise, so the next drain
    // respawns it — parity with the main-thread loader's retry policy.
    private bindWorker(): Promise<EngineWorkerLike> {
        if (this.workerBind === null) {
            const started = this.doBindWorker();
            const wrapped = started.catch((err: unknown) => {
                if (this.workerBind === wrapped) this.workerBind = null;
                throw err;
            });
            this.workerBind = wrapped;
        }
        return this.workerBind;
    }

    private async doBindWorker(): Promise<EngineWorkerLike> {
        const handle = await this.ensureEngine();
        const worker = this.spawnWorker();
        this.worker = worker;
        worker.addEventListener("message", (event: MessageEvent) => this.onWorkerMessage(event));
        worker.addEventListener("error", (event: ErrorEvent) => this.onWorkerError(event, worker));
        try {
            await this.request(worker, {
                kind: "bind",
                libPaths: this.libPaths,
                handle: handle.toString(10),
            });
        } catch (err) {
            // The worker could not load the same lib this thread did: warn the
            // documented line and leave the retry to the next mutation.
            worker.terminate();
            this.worker = null;
            this.warn(`setr-server: warning: ${err instanceof Error ? err.message : String(err)}`);
            throw err;
        }
        return worker;
    }

    private request(
        worker: EngineWorkerLike,
        message: WorkerRequestInput,
    ): Promise<EngineCallResult | undefined> {
        const id = this.nextRequestId++;
        return new Promise<EngineCallResult | undefined>((resolve, reject) => {
            this.pendingReplies.set(id, { resolve, reject });
            try {
                worker.postMessage({ ...message, id });
            } catch (err) {
                // A terminated worker can refuse the post: settle the request
                // instead of leaving an entry no reply will ever clear.
                this.pendingReplies.delete(id);
                reject(err instanceof Error ? err : new Error(String(err)));
            }
        });
    }

    private onWorkerMessage(event: MessageEvent): void {
        const response = event.data as WorkerResponse;
        const pending = this.pendingReplies.get(response.id);
        if (pending === undefined) return;
        this.pendingReplies.delete(response.id);
        if (response.ok) pending.resolve(response.result);
        else pending.reject(new Error(response.error));
    }

    private onWorkerError(event: ErrorEvent, worker: EngineWorkerLike): void {
        // A worker-level failure settles every reply the main thread waits on;
        // otherwise a dead worker would leave a drain pending forever.
        const error = new Error(event.message === "" ? "engine worker error" : event.message);
        for (const [id, pending] of this.pendingReplies) {
            this.pendingReplies.delete(id);
            pending.reject(error);
        }
        // Dropping the binding is part of the same guarantee: a dead worker
        // still accepts postMessage silently and never answers, so a later drain
        // that kept it would wait forever instead of retrying. The next drain
        // respawns and re-binds (the same recovery as a failed bind).
        if (this.worker === worker) {
            this.worker = null;
            this.workerBind = null;
            worker.terminate();
        }
    }

    // Destroys the engine and resets the lifecycle; safe anytime. The lifecycle
    // clears SYNCHRONOUSLY, then the worker is stopped — requests reach it in
    // order, so the stop reply arrives after an in-flight run's reply and the
    // engine is quiescent — and only then is the captured handle destroyed on
    // this thread. Waiting for that reply is what makes the destroy safe (the
    // worker borrows the handle), so close() outlives an in-flight pass; a later
    // start() reuses the already-dlopen'd library (doStart returns early) and
    // only the next tool call re-creates the engine.
    //
    // The synchronous clear is load-bearing (chat reconfigure calls this
    // fire-and-forget while a turn may hold a live engine): `connected` flips
    // false and a later tool call re-creates before the awaits below resume, so
    // no caller can keep using a handle this method is about to destroy.
    //
    // INVARIANT this relies on: the handle/createPromise clears below are only
    // correct because no `await` can be interleaved between ensureEngine() and
    // doCreate's `this.handle = ...` assignment — doCreate's single await is
    // this.start(), and doStart's body is synchronous (a loop of dlopen calls
    // that either returns or throws), so it settles within the same microtask
    // chain (the same reason an in-flight drain cannot re-create the engine
    // after this clear: its bindWorker/ensureEngine ran before the first await).
    // If doStart ever gains a genuinely async step, doCreate can resume AFTER
    // this method ran and set this.handle on a client that is supposed to be
    // closed, leaking that engine until the next close(); a generation guard (or
    // awaiting in-flight creates here) becomes required at that point.
    async close(): Promise<void> {
        this.driver.stop();
        const handle = this.handle;
        this.handle = null;
        this.createPromise = null;
        this.startPromise = null;
        const bind = this.workerBind;
        if (bind !== null) {
            try {
                await bind;
            } catch {
                // The bind failure warned when it happened; there is no worker.
            }
        }
        const worker = this.worker;
        this.worker = null;
        this.workerBind = null;
        if (worker !== null) {
            // The worker answers in order, so awaiting this reply settles every
            // request posted before it; nothing is left dangling. A request
            // posted after it belongs to a worker a later drain spawned (the
            // lazy re-create) and is settled by that worker, not this one.
            try {
                await this.request(worker, { kind: "stop" });
            } catch {
                // A lost stop reply means the worker died; terminate anyway.
            }
            worker.terminate();
        }
        if (handle !== null && this.lib !== null) {
            this.lib.setrEngineDestroy(handle);
        }
    }
}
