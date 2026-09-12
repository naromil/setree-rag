// EngineClient unit tests — the FFI loader and the maintenance worker are
// injected seams, so bun test NEVER dlopens the real engine library and never
// spawns a real Worker. These pin the pure logic: lib path handling, lazy and
// single-flight create, engine-result -> ToolResult mapping, the verbatim error
// texts, the enqueue-armed cadence, the worker bind/run mapping, and the close
// ordering. Real-lib behavior is verified end-to-end in
// tests/orchestrator.test.ts.

import { describe, expect, test } from "bun:test";

import { EngineClient, type EngineWorkerLike } from "../../src/engine/client.ts";
import { kQuiescenceWindowMs } from "../../src/engine/drain.ts";
import type { EngineCallResult, WorkerRequest, WorkerResponse } from "../../src/engine/protocol.ts";
import { kNullResultPointerMessage, type EngineLibSymbols } from "../../src/engine/worker.ts";
import { kTools } from "../../src/mcp/registry.ts";

// The pass, the debounce timer and the worker are all injected, so draining the
// microtask queue is a complete, timer-free wait for the client's chains.
async function flush(): Promise<void> {
    for (let i = 0; i < 16; i++) {
        await Promise.resolve();
    }
}

interface FakeEngineLib extends EngineLibSymbols {
    creates: number;
    /** The create documents, in create order (config-precedence assertions). */
    configs: string[];
    calls: Array<{ op: string; argsJson: string }>;
    /** The handles observed per call, in call order (precision assertions). */
    handles: unknown[];
    destroys: number;
    /** The destroyed handles, in destroy order (ownership assertions). */
    destroyed: bigint[];
}

function makeFakeLib(
    overrides: Partial<EngineLibSymbols> = {},
    events: string[] = [],
): FakeEngineLib {
    // The default handlers count invocations AND honor the per-test overrides
    // (chained, so an overridden create/call still ticks the counters).
    const customCreate = overrides.setrEngineCreate;
    const customCall = overrides.setrEngineCall;
    const lib: FakeEngineLib = {
        creates: 0,
        configs: [],
        calls: [],
        handles: [],
        destroys: 0,
        destroyed: [],
        setrEngineCreate(configJson: string): string {
            lib.creates += 1;
            lib.configs.push(configJson);
            if (customCreate !== undefined) return customCreate(configJson);
            return JSON.stringify({ ok: true, handle: "42", warnings: [] });
        },
        setrEngineCall(handle: bigint, op: string, argsJson: string): string {
            lib.calls.push({ op, argsJson });
            lib.handles.push(handle);
            if (customCall !== undefined) return customCall(handle, op, argsJson);
            return JSON.stringify({ ok: true, content: `ran ${op}`, isError: false, payload: {} });
        },
        setrEngineDestroy(handle: bigint): void {
            lib.destroys += 1;
            lib.destroyed.push(handle);
            events.push("destroy");
        },
    };
    return lib;
}

type WorkerReplyBody = { ok: true; result?: EngineCallResult } | { ok: false; error: string };

interface FakeWorkerState {
    /** When set, `bind` answers ok:false with this text. */
    bindError: string | null;
    /** The `run` reply body. */
    run: WorkerReplyBody;
    /** When set, `run` emits this worker error instead of replying. */
    errorOnRun: string | null;
    /** When true, a `run` is held until release(): later requests wait. */
    holdRun: boolean;
    /** When true, a `stop` is held until release(): the reply waits. */
    holdStop: boolean;
}

// A worker with the real one's serialization: requests are answered in order,
// so a held run blocks everything posted after it. Once an error event fires
// the fake is DEAD, exactly like a crashed Bun Worker: it still accepts
// postMessage and never answers again.
class FakeWorker implements EngineWorkerLike {
    readonly sent: WorkerRequest[] = [];
    terminated = 0;
    private readonly queue: WorkerRequest[] = [];
    private readonly messageListeners: Array<(event: MessageEvent) => void> = [];
    private readonly errorListeners: Array<(event: ErrorEvent) => void> = [];
    private held: WorkerRequest | null = null;
    private dead = false;

    constructor(
        private readonly state: FakeWorkerState,
        private readonly events: string[],
    ) {}

    postMessage(message: unknown): void {
        const request = message as WorkerRequest;
        this.sent.push(request);
        if (request.kind === "stop") this.events.push("stop");
        if (this.dead) return;
        this.queue.push(request);
        this.pump();
    }

    addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
    addEventListener(type: "error", listener: (event: ErrorEvent) => void): void;
    addEventListener(
        type: "message" | "error",
        listener: ((event: MessageEvent) => void) | ((event: ErrorEvent) => void),
    ): void {
        if (type === "message") {
            this.messageListeners.push(listener as (event: MessageEvent) => void);
        } else {
            this.errorListeners.push(listener as (event: ErrorEvent) => void);
        }
    }

    terminate(): void {
        this.terminated += 1;
        this.events.push("terminate");
    }

    /** Answers the held request (if any), letting the queue proceed. */
    release(): void {
        const held = this.held;
        this.held = null;
        if (held !== null) this.answer(held);
        this.pump();
    }

    private pump(): void {
        while (!this.dead && this.held === null) {
            const request = this.queue.shift();
            if (request === undefined) break;
            if (
                (request.kind === "run" && this.state.holdRun) ||
                (request.kind === "stop" && this.state.holdStop)
            ) {
                this.held = request;
                break;
            }
            this.answer(request);
        }
    }

    private answer(request: WorkerRequest): void {
        if (request.kind === "run" && this.state.errorOnRun !== null) {
            this.dead = true;
            const error = { message: this.state.errorOnRun } as ErrorEvent;
            for (const listener of this.errorListeners) listener(error);
            return;
        }
        let response: WorkerResponse;
        if (request.kind === "bind") {
            response =
                this.state.bindError === null
                    ? { id: request.id, ok: true }
                    : { id: request.id, ok: false, error: this.state.bindError };
        } else if (request.kind === "run") {
            const reply = this.state.run;
            response = !reply.ok
                ? { id: request.id, ok: false, error: reply.error }
                : reply.result === undefined
                  ? { id: request.id, ok: true }
                  : { id: request.id, ok: true, result: reply.result };
        } else {
            response = { id: request.id, ok: true };
        }
        for (const listener of this.messageListeners) {
            listener({ data: response } as MessageEvent);
        }
    }
}

interface FakeTimers {
    now: () => number;
    schedule: (fn: () => void, ms: number) => unknown;
    cancel: (handle: unknown) => void;
    fireTimer(): void;
    readonly schedules: number;
    readonly pendingMs: number | undefined;
}

function makeTimers(events: string[]): FakeTimers {
    let timer: { fn: () => void; ms: number } | null = null;
    let schedules = 0;
    return {
        now: () => 0,
        schedule: (fn: () => void, ms: number) => {
            schedules += 1;
            const handle = { fn, ms };
            timer = handle;
            return handle;
        },
        cancel: (handle: unknown) => {
            events.push("cancel");
            if (timer === handle) timer = null;
        },
        fireTimer: () => {
            const handle = timer;
            timer = null;
            handle?.fn();
        },
        get schedules(): number {
            return schedules;
        },
        get pendingMs(): number | undefined {
            return timer?.ms;
        },
    };
}

interface ClientEnv {
    client: EngineClient;
    lib: FakeEngineLib;
    state: FakeWorkerState;
    workers: FakeWorker[];
    warnings: string[];
    timers: FakeTimers;
    /** Teardown order markers: cancel / stop / terminate / destroy. */
    events: string[];
}

function makeEnv(overrides: Partial<EngineLibSymbols> = {}): ClientEnv {
    const events: string[] = [];
    const lib = makeFakeLib(overrides, events);
    const libPaths = ["fake-lib.so"];
    const warnings: string[] = [];
    const workers: FakeWorker[] = [];
    const state: FakeWorkerState = {
        bindError: null,
        run: { ok: true, result: { ok: true, content: "", isError: false, payload: {} } },
        errorOnRun: null,
        holdRun: false,
        holdStop: false,
    };
    const timers = makeTimers(events);
    const client = new EngineClient(
        { dbPath: "/tmp/test.db" },
        {
            openLib: (path: string) => {
                if (path !== libPaths[0]) throw new Error(`no lib at ${path}`);
                return lib;
            },
            libPaths,
            spawnWorker: () => {
                const worker = new FakeWorker(state, events);
                workers.push(worker);
                return worker;
            },
            warn: (line: string) => warnings.push(line),
            now: timers.now,
            schedule: timers.schedule,
            cancel: timers.cancel,
        },
    );
    return { client, lib, state, workers, warnings, timers, events };
}

describe("EngineClient lifecycle and mapping", () => {
    test("listTools returns the registry descriptors without loading anything", async () => {
        const { client, lib } = makeEnv();
        const tools = await client.listTools();
        expect(tools.map((tool) => tool.name)).toEqual(kTools.map((tool) => tool.name));
        expect(lib.creates).toBe(0);
        expect(client.connected).toBe(false);
    });

    test("engine create is lazy; close destroys and allows recreate", async () => {
        const env = makeEnv();
        const { client, lib } = env;
        const first = await client.callTool("stats", {});
        expect(lib.creates).toBe(1);
        expect(lib.calls).toEqual([{ op: "stats", argsJson: "{}" }]);
        expect(client.connected).toBe(true);
        expect(first).toEqual({ content: "ran stats", isError: false });
        await client.callTool("stats", {});
        expect(lib.creates).toBe(1); // no second create
        await client.close();
        expect(lib.destroys).toBe(1);
        expect(client.connected).toBe(false);
        await client.callTool("stats", {});
        expect(lib.creates).toBe(2);
    });

    test("concurrent first calls share one create (single-flight)", async () => {
        const { client, lib } = makeEnv();
        const [stats, retrieved] = await Promise.all([
            client.callTool("stats", {}),
            client.callTool("retrieve", { prompt: "tower" }),
        ]);
        expect(lib.creates).toBe(1);
        expect(stats).toEqual({ content: "ran stats", isError: false });
        expect(retrieved).toEqual({ content: "ran retrieve", isError: false });
    });

    test("ok mapping carries content and isError; engineRunner is the unwrapped ToolRunner face", async () => {
        const { client } = makeEnv({
            setrEngineCall: () =>
                JSON.stringify({ ok: true, content: "stats: nodes=3", isError: true, payload: {} }),
        });
        const result = await client.engineRunner.callTool("stats", {});
        expect(result).toEqual({ text: "stats: nodes=3", isError: true });
        // The ChatClient face wraps the same text as `content`.
        expect(await client.callTool("stats", {})).toEqual({
            content: "stats: nodes=3",
            isError: true,
        });
    });

    test('kind "handler" becomes an isError ToolResult', async () => {
        const { client } = makeEnv({
            setrEngineCall: () => JSON.stringify({ ok: false, kind: "handler", text: "boom" }),
        });
        const result = await client.engineRunner.callTool("stats", {});
        expect(result).toEqual({ text: "boom", isError: true });
        expect(await client.callTool("stats", {})).toEqual({ content: "boom", isError: true });
    });

    test('kind "internal" and invalid call JSON throw ToolCallError(-32603) in the runner; chat face wraps', async () => {
        const internal = makeEnv({
            setrEngineCall: () => JSON.stringify({ ok: false, kind: "internal" }),
        });
        await expect(internal.client.engineRunner.callTool("stats", {})).rejects.toMatchObject({
            name: "ToolCallError",
            code: -32603,
            message: "Internal error",
        });
        await expect(internal.client.callTool("stats", {})).rejects.toThrow(
            "mcp: tool call failed: Internal error",
        );

        const broken = makeEnv({ setrEngineCall: () => "{not json" });
        await expect(broken.client.callTool("stats", {})).rejects.toThrow(
            "mcp: tool call failed: Internal error",
        );
    });

    test("unknown tool and invalid arguments fail before any engine create", async () => {
        const { client, lib } = makeEnv();
        await expect(client.callTool("nope", {})).rejects.toThrow(
            "mcp: tool call failed: Method not found",
        );
        await expect(client.callTool("retrieve", { prompt: 42 })).rejects.toThrow(
            "mcp: tool call failed: Invalid params",
        );
        expect(lib.creates).toBe(0);
    });

    test("create failure throws the verbatim engine-failed-to-start text", async () => {
        const { client } = makeEnv({
            setrEngineCreate: () =>
                JSON.stringify({ ok: false, error: 'config file /x: unknown key "mcp.command"' }),
        });
        await expect(client.callTool("stats", {})).rejects.toThrow(
            'mcp: engine failed to start: config file /x: unknown key "mcp.command"',
        );
    });

    test("updateEngineConfig feeds the create document; undefined clears the mcp.* fields", async () => {
        // The reconfigure channel (a chat-config save): createEngineConfig owns
        // the precedence, this pins that the client's own field reaches it and
        // that clearing it drops the overrides again.
        const env = makeEnv();
        env.client.updateEngineConfig({ defaultBudget: 77, beta: 0.5 });
        await env.client.callTool("stats", {});
        expect(JSON.parse(env.lib.configs[0] ?? "{}")).toEqual({
            config_file: "",
            overrides: { db_path: "/tmp/test.db", default_budget: 77, beta: 0.5 },
        });
        await env.client.close();
        env.client.updateEngineConfig(undefined);
        await env.client.callTool("stats", {});
        expect(JSON.parse(env.lib.configs[1] ?? "{}")).toEqual({
            config_file: "",
            overrides: { db_path: "/tmp/test.db" },
        });
    });

    test("create warnings print through the warn seam as setr-server: warning lines", async () => {
        const { client, warnings } = makeEnv({
            setrEngineCreate: () =>
                JSON.stringify({
                    ok: true,
                    handle: "7",
                    warnings: ["w1 — starting with an empty tree", "w2"],
                }),
        });
        await client.callTool("stats", {});
        expect(warnings).toEqual([
            "setr-server: warning: w1 — starting with an empty tree",
            "setr-server: warning: w2",
        ]);
    });

    test("eager create() (the mcp-role boot) creates the engine and reports warnings", async () => {
        const { client, lib, warnings } = makeEnv({
            setrEngineCreate: () => JSON.stringify({ ok: true, handle: "9", warnings: ["w"] }),
        });
        await client.start();
        await client.create();
        expect(lib.creates).toBe(1);
        expect(client.connected).toBe(true);
        expect(warnings).toEqual(["setr-server: warning: w"]);
    });

    test("load failure: verbatim text with the tried paths and the last loader detail", async () => {
        const client = new EngineClient(
            { dbPath: "/tmp/test.db" },
            {
                openLib: () => {
                    throw new Error("cannot open shared object file");
                },
                libPaths: ["/no/a.so", "/no/b.so"],
            },
        );
        await expect(client.start()).rejects.toThrow(
            "mcp: cannot load engine library (tried: /no/a.so, /no/b.so): cannot open shared object file",
        );
    });

    test("loader tries paths in order and keeps the first success", async () => {
        const lib = makeFakeLib();
        const tried: string[] = [];
        const client = new EngineClient(
            { dbPath: "/tmp/test.db" },
            {
                openLib: (path: string) => {
                    tried.push(path);
                    if (path === "/no/a.so") throw new Error("nope");
                    return lib;
                },
                libPaths: ["/no/a.so", "/ok/b.so"],
            },
        );
        await client.start();
        expect(tried).toEqual(["/no/a.so", "/ok/b.so"]);
        await client.callTool("stats", {});
        expect(lib.creates).toBe(1);
    });

    test("close is safe before any start/create; start retries after a failed load", async () => {
        const { client } = makeEnv();
        await client.close();
        expect(client.connected).toBe(false);
        const failing = new EngineClient(
            { dbPath: "/tmp/test.db" },
            {
                openLib: () => {
                    throw new Error("boom");
                },
                libPaths: ["/no/lib.so"],
            },
        );
        await expect(failing.start()).rejects.toThrow("mcp: cannot load engine library");
        // A failed start must not wedge the client: a second start retries.
        await expect(failing.start()).rejects.toThrow("mcp: cannot load engine library");
    });

    test("the handle round-trips as a bigint, including values above 2^53", async () => {
        // A 64-bit pointer need not fit in a double: Number() would round it
        // and every later call would pass a wrong pointer.
        const huge = "18446744073709551615";
        const { client, lib } = makeEnv({
            setrEngineCreate: () => JSON.stringify({ ok: true, handle: huge, warnings: [] }),
        });
        await client.callTool("stats", {});
        expect(client.connected).toBe(true);
        await client.callTool("stats", {});
        expect(lib.handles).toEqual([
            BigInt(huge),
            BigInt(huge), // unchanged: no double rounding on the way back in
        ]);
    });

    test("a malformed handle is reported as a create failure, not a raw conversion error", async () => {
        // The handle arrives as decimal text; anything else must not escape as
        // a bare SyntaxError from however BigInt() happens to complain.
        const { client } = makeEnv({
            setrEngineCreate: () =>
                JSON.stringify({ ok: true, handle: "not-a-number", warnings: [] }),
        });
        await expect(client.create()).rejects.toThrow(
            "mcp: engine failed to start: invalid handle not-a-number",
        );
        expect(client.connected).toBe(false);
    });

    test("a null result pointer is a transport failure, not an empty response", async () => {
        // create: the engine could not allocate the result string.
        const { client } = makeEnv({
            setrEngineCreate: () => {
                throw new Error(kNullResultPointerMessage);
            },
        });
        await expect(client.create()).rejects.toThrow(
            `mcp: engine failed to start: ${kNullResultPointerMessage}`,
        );
        // call: the same failure on the tool path is an internal tool error.
        const onCall = makeEnv({
            setrEngineCall: () => {
                throw new Error(kNullResultPointerMessage);
            },
        });
        await expect(onCall.client.engineRunner.callTool("stats", {})).rejects.toMatchObject({
            name: "ToolCallError",
            code: -32603,
            message: "Internal error",
        });
        // The chat face wraps it in the documented spawned-client text.
        await expect(onCall.client.callTool("stats", {})).rejects.toThrow(
            "mcp: tool call failed: Internal error",
        );
    });
});

describe("EngineClient maintenance seam", () => {
    test("an accepted insert arms the cadence; the first drain spawns and binds the worker", async () => {
        const env = makeEnv();
        expect(await env.client.callTool("insert", { assertion: "x" })).toEqual({
            content: "ran insert",
            isError: false,
        });
        // The worker is not spawned by the tool call: only the debounce is armed.
        expect(env.workers.length).toBe(0);
        expect(env.timers.schedules).toBe(1);
        expect(env.timers.pendingMs).toBe(kQuiescenceWindowMs);

        env.timers.fireTimer();
        await flush();
        expect(env.workers.length).toBe(1);
        expect(env.workers[0].sent).toEqual([
            { id: 1, kind: "bind", libPaths: ["fake-lib.so"], handle: "42" },
            { id: 2, kind: "run" },
        ]);
        // The handle is the main thread's (created once, never re-created).
        expect(env.lib.creates).toBe(1);
    });

    test("reads never arm the cadence; a refused mutation does not either", async () => {
        const env = makeEnv();
        await env.client.callTool("stats", {});
        await env.client.callTool("retrieve", { prompt: "tower" });
        expect(env.timers.schedules).toBe(0);

        // setr_switch is an accepted write that queues no mutation (it swaps the
        // tree itself), so it must not arm a drain.
        await env.client.callTool("setr_switch", { source_path: "/tmp/other.db" });
        expect(env.timers.schedules).toBe(0);

        // An isError ack (a refused mutation) queued nothing to drain.
        const refused = makeEnv({
            setrEngineCall: () =>
                JSON.stringify({
                    ok: true,
                    content: "insert: assertion must not be blank",
                    isError: true,
                    payload: {},
                }),
        });
        await refused.client.callTool("insert", { assertion: "  " });
        expect(refused.timers.schedules).toBe(0);
    });

    test("a run reply's channels map to two severities; a missing/odd channel reads as empty", async () => {
        const env = makeEnv();
        // A lib that predates the split: progress only, no `failures` field, and
        // one non-string entry that must be dropped rather than rendered.
        env.state.run = {
            ok: true,
            result: {
                ok: true,
                content: "maintenance pass complete",
                isError: false,
                payload: { mutated: true, messages: ["inserted: id=1 affected_path=[0]", 7] },
            },
        };
        await env.client.callTool("insert", { assertion: "x" });
        env.timers.fireTimer();
        await flush();
        expect(env.warnings).toEqual(["setr-server: inserted: id=1 affected_path=[0]"]);

        env.state.run = {
            ok: true,
            result: {
                ok: true,
                content: "maintenance pass complete",
                isError: false,
                payload: {
                    mutated: true,
                    messages: ["build complete: nodes=2"],
                    failures: ["maintenance: pass failed: LLM timeout", 404],
                },
            },
        };
        await env.client.callTool("insert", { assertion: "y" });
        env.timers.fireTimer();
        await flush();
        expect(env.warnings).toEqual([
            "setr-server: inserted: id=1 affected_path=[0]",
            "setr-server: build complete: nodes=2",
            "setr-server: warning: maintenance: pass failed: LLM timeout",
        ]);
    });

    test("an error run reply warns maintenance: drain failed and stops the loop", async () => {
        const env = makeEnv();
        env.state.run = { ok: false, error: "engine maintenance_run reported an internal error" };
        await env.client.callTool("insert", { assertion: "x" });
        env.timers.fireTimer();
        await flush();
        expect(env.warnings).toEqual([
            "maintenance: drain failed: engine maintenance_run reported an internal error",
        ]);
        // The loop is stopped (no hot retry) but the next mutation re-arms it
        // on the same bound worker.
        await env.client.callTool("insert", { assertion: "y" });
        expect(env.timers.schedules).toBe(2);
        expect(env.workers.length).toBe(1);
    });

    test("a worker error event fails the in-flight drain, drops the dead worker, and the next drain respawns", async () => {
        const env = makeEnv();
        env.state.errorOnRun = "worker crashed";
        await env.client.callTool("insert", { assertion: "x" });
        env.timers.fireTimer();
        await flush();
        expect(env.warnings).toEqual(["maintenance: drain failed: worker crashed"]);
        // A crashed worker still accepts postMessage and never answers, so it is
        // dropped: keeping it would make every later drain wait forever.
        expect(env.workers[0].terminated).toBe(1);

        env.state.errorOnRun = null;
        await env.client.callTool("insert", { assertion: "y" });
        expect(env.timers.pendingMs).toBe(kQuiescenceWindowMs);
        env.timers.fireTimer();
        await flush();
        expect(env.workers.length).toBe(2);
        expect(env.workers[1].sent.map((message) => message.kind)).toEqual(["bind", "run"]);
        expect(env.warnings).toEqual(["maintenance: drain failed: worker crashed"]);
    });

    test("a bind failure warns the loader text; the next mutation respawns the worker", async () => {
        const env = makeEnv();
        env.state.bindError = "mcp: cannot load engine library (tried: /no/lib.so): nope";
        await env.client.callTool("insert", { assertion: "x" });
        env.timers.fireTimer();
        await flush();
        expect(env.warnings).toEqual([
            "setr-server: warning: mcp: cannot load engine library (tried: /no/lib.so): nope",
            "maintenance: drain failed: mcp: cannot load engine library (tried: /no/lib.so): nope",
        ]);
        expect(env.workers[0].terminated).toBe(1);

        // The failed worker was dropped: the next drain spawns a fresh one.
        env.state.bindError = null;
        await env.client.callTool("insert", { assertion: "y" });
        env.timers.fireTimer();
        await flush();
        expect(env.workers.length).toBe(2);
        expect(env.workers[1].sent.map((message) => message.kind)).toEqual(["bind", "run"]);
    });

    test("close stops the cadence, stops the worker, terminates it, then destroys the engine", async () => {
        const env = makeEnv();
        await env.client.callTool("insert", { assertion: "x" });
        env.timers.fireTimer(); // spawn + bind + run
        await flush();
        // Arm a pending debounce so the cadence's cancel is observable too.
        await env.client.callTool("insert", { assertion: "y" });
        expect(env.timers.pendingMs).toBe(kQuiescenceWindowMs);

        await env.client.close();
        expect(env.events).toEqual(["cancel", "stop", "terminate", "destroy"]);
        expect(env.workers[0].sent.map((message) => message.kind)).toEqual(["bind", "run", "stop"]);
        expect(env.client.connected).toBe(false);
    });

    test("close settles an in-flight pass before stopping the worker and destroying the engine", async () => {
        const env = makeEnv();
        env.state.holdRun = true;
        await env.client.callTool("insert", { assertion: "x" });
        env.timers.fireTimer();
        await flush();
        expect(env.workers[0].sent.map((message) => message.kind)).toEqual(["bind", "run"]);

        let closed = false;
        const closing = env.client.close().then(() => {
            closed = true;
        });
        // The lifecycle clears synchronously: `connected` flips false before any
        // await resumes, so a caller cannot keep using a handle being destroyed.
        expect(env.client.connected).toBe(false);
        await flush();
        // The stop is queued behind the running pass: nothing is torn down yet.
        expect(closed).toBe(false);
        expect(env.workers[0].terminated).toBe(0);
        expect(env.lib.destroys).toBe(0);

        env.workers[0].release();
        await closing;
        expect(env.workers[0].sent.map((message) => message.kind)).toEqual(["bind", "run", "stop"]);
        expect(env.events).toEqual(["stop", "terminate", "destroy"]);
        expect(env.client.connected).toBe(false);
    });

    test("close owns only its own handle: a tool call during its awaits re-creates and keeps draining", async () => {
        // Distinct handles per create, so ownership is observable.
        let nextHandle = 42;
        const env = makeEnv({
            setrEngineCreate: () =>
                JSON.stringify({ ok: true, handle: String((nextHandle += 1)), warnings: [] }),
        });
        await env.client.callTool("insert", { assertion: "x" });
        env.timers.fireTimer();
        await flush();
        expect(env.workers[0].sent).toMatchObject([
            { kind: "bind", libPaths: ["fake-lib.so"], handle: "43" },
            { kind: "run" },
        ]);

        // close() is held on the stop reply below, so its awaits are open; the
        // re-created worker's pass is held too, so it is still in flight when
        // close() reaches its teardown.
        env.state.holdStop = true;
        env.state.holdRun = true;
        const closing = env.client.close();
        await flush();
        expect(env.lib.destroyed).toEqual([]);

        // A tool call in that window lazily re-creates the engine and its own
        // worker; close() must leave both to the live client.
        await env.client.callTool("insert", { assertion: "y" });
        env.timers.fireTimer();
        await flush();
        expect(env.lib.creates).toBe(2);
        expect(env.workers.length).toBe(2);
        expect(env.workers[1].sent).toMatchObject([
            { kind: "bind", libPaths: ["fake-lib.so"], handle: "44" },
            { kind: "run" },
        ]);

        env.state.holdStop = false;
        env.workers[0].release();
        await closing;
        expect(env.lib.destroyed).toEqual([43n]); // never the re-created handle
        expect(env.workers[1].terminated).toBe(0);

        // The re-created worker's pass was still in flight across close(), so
        // its reply proves close() did not drop the request: the drain settles
        // and the next mutation arms a fresh debounce.
        env.workers[1].release();
        await flush();
        await env.client.callTool("insert", { assertion: "z" });
        expect(env.timers.schedules).toBe(3);
        expect(env.timers.pendingMs).toBe(kQuiescenceWindowMs);
    });
});
