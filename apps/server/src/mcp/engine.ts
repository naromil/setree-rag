// The embedded C++ engine adapter (ADR-0026): dlopens the engine shared lib
// (apps/server/native/libsetr-engine.{so,dylib,dll} — the build-release/ tree
// first, then build/; SETR_ENGINE_LIB overrides) via bun:ffi and drives the
// extern-C surface (setr_engine_create / _call / _destroy / _free — see
// engine_api.{hpp,cpp} in apps/server/native). FFI calls are synchronous on
// the JS thread; every engine op is bounded by the engine's own caps (ADR-0026
// §2).
//
// The char*-returning symbols are read through CString and freed via
// setr_engine_free right after the clone — the adapter (EngineLibSymbols) never
// leaks a pointer. All JSON passed in/out mirrors the C++ contract:
//   create:  {"config_file": "<path>"|"", "overrides": {...}} ->
//            {"ok":true,"handle":"<uintptr decimal>","warnings":[...]} | {"ok":false,"error":"<detail>"}
//   call:    {"ok":true,"content":"<text>","isError":bool} |
//            {"ok":false,"kind":"handler","text":"<what>"} | {"ok":false,"kind":"internal"}
//
// Testability: EngineClient never dlopens in bun tests — the loader is an
// injected seam (deps.openLib/libPaths) and the pure logic (createConfig
// precedence, result mapping, error texts) is unit-tested against fakes.

import { CString, dlopen, suffix } from "bun:ffi";

import type { Options } from "../cli.ts";
import { kEngineFieldFileKeys, type EngineConfig } from "../chat/config.ts";
import { kTools, type McpTool } from "./registry.ts";
import type { ChatClient, McpCallResult, McpToolDescriptor, ToolResult } from "./types.ts";
import { runTool, ToolCallError, kInternalError, type ToolRunner } from "./protocol.ts";

export type EngineLibSymbols = {
    // Each method returns the malloc'd JSON result text (already cloned and
    // freed); `handle` is the engine pointer as a bigint — the C++ side hands
    // it back as decimal text and a uintptr need not fit in a double.
    setrEngineCreate(configJson: string): string;
    setrEngineCall(handle: bigint, op: string, argsJson: string): string;
    setrEngineDestroy(handle: bigint): void;
};

// The real dlopen adapter — the ONLY place bun:ffi is used. Pointer string
// args must be passed as null-terminated byte buffers (Bun does not convert
// JS strings to pointers); the buffers stay alive for the synchronous call.
function toCString(text: string): Uint8Array {
    return new TextEncoder().encode(text + "\0");
}

/** A result pointer that never arrived: the engine could not allocate one. */
export const kNullResultPointerMessage = "engine returned a null result pointer";

function openEngineLib(path: string): EngineLibSymbols {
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

// Candidate library paths, in load order. SETR_ENGINE_LIB (non-empty) wins;
// otherwise the Release build tree is tried FIRST, then the Debug tree — a
// Debug-tree lib is ASan-instrumented and unusable under bun (crash at the
// C++ exception boundary — ADR-0026 §8), so it is the fallback, never the
// default when a Release tree exists.
// repoRoot is four directories up from src/mcp/ (mcp -> src -> server -> apps
// -> repo root).
export function resolveEngineLibPaths(
    repoRoot: string = joinUp(import.meta.dir, 4),
    env: Record<string, string | undefined> = process.env,
): string[] {
    const explicit = env["SETR_ENGINE_LIB"];
    if (explicit !== undefined && explicit !== "") return [explicit];
    return [
        `${repoRoot}/build-release/apps/server/native/libsetr-engine.${suffix}`,
        `${repoRoot}/build/apps/server/native/libsetr-engine.${suffix}`,
    ];
}

function joinUp(dir: string, levels: number): string {
    let out = dir;
    for (let i = 0; i < levels; i++) {
        out = out.slice(0, out.lastIndexOf("/"));
    }
    return out;
}

// The engine CLI fields parsed by src/cli.ts (Options), in the shape the
// EngineClient consumes. dbPath is always set (--db is required in every
// role); everything else is present only when the flag was given.
export interface EngineCliOptions {
    dbPath: string;
    configPath?: string;
    modelPath?: string;
    vocabPath?: string;
    llmBaseUrl?: string;
    llmModel?: string;
    llmApiKey?: string;
    llmTimeoutS?: number;
    beta?: number;
    tau?: number;
    defaultBudget?: number;
    maxConcurrency?: number;
    contextWindow?: number;
}

export function engineCliFromOptions(opts: Options): EngineCliOptions {
    return {
        dbPath: opts.dbPath,
        ...(opts.configPath !== undefined ? { configPath: opts.configPath } : {}),
        ...(opts.modelPath !== undefined ? { modelPath: opts.modelPath } : {}),
        ...(opts.vocabPath !== undefined ? { vocabPath: opts.vocabPath } : {}),
        ...(opts.llmBaseUrl !== undefined ? { llmBaseUrl: opts.llmBaseUrl } : {}),
        ...(opts.llmModel !== undefined ? { llmModel: opts.llmModel } : {}),
        ...(opts.llmApiKey !== undefined ? { llmApiKey: opts.llmApiKey } : {}),
        ...(opts.llmTimeoutS !== undefined ? { llmTimeoutS: opts.llmTimeoutS } : {}),
        ...(opts.beta !== undefined ? { beta: opts.beta } : {}),
        ...(opts.tau !== undefined ? { tau: opts.tau } : {}),
        ...(opts.defaultBudget !== undefined ? { defaultBudget: opts.defaultBudget } : {}),
        ...(opts.maxConcurrency !== undefined ? { maxConcurrency: opts.maxConcurrency } : {}),
        ...(opts.contextWindow !== undefined ? { contextWindow: opts.contextWindow } : {}),
    };
}

type EngineCreateResult =
    { ok: true; handle: string; warnings: string[] } | { ok: false; error: string };

type EngineCallResult =
    | { ok: true; content: string; isError: boolean }
    | { ok: false; kind: "handler" | "internal"; text?: string };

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

// The chat config's camel engine fields, mapped to the engine's FFI override
// keys. The overrides equal the chat-config FILE keys (config.ts
// kEngineFieldFileKeys) except model/vocab, which the engine names
// model_path/vocab_path — derived from the canonical map and typed over every
// EngineConfig field, so a new engine field must be added here (or in
// config.ts) or the build fails.
const kEngineCfgToSnake: Record<keyof EngineConfig, string> = {
    ...kEngineFieldFileKeys,
    model: "model_path",
    vocab: "vocab_path",
};

export interface EngineClientDeps {
    openLib?: (path: string) => EngineLibSymbols;
    libPaths?: string[];
    // Warning sink (stderr in production); injectable for tests.
    warn?: (line: string) => void;
}

// In-process engine client: ChatClient for the chat session and ToolRunner for
// the protocol server (engineRunner). Lifecycle: start() dlopens (idempotent,
// single-flight); the engine CREATE happens lazily inside the first tool call
// (recorded deviation from the old spawn-on-tools/list — ADR-0026); close()
// destroys the engine and resets so a later start() works again.
export class EngineClient implements ChatClient {
    private readonly cli: EngineCliOptions;
    private readonly openLib: (path: string) => EngineLibSymbols;
    private readonly libPaths: string[];
    private readonly warn: (line: string) => void;
    private engineCfg: EngineConfig | undefined;
    private lib: EngineLibSymbols | null = null;
    private startPromise: Promise<void> | null = null;
    private handle: bigint | null = null;
    private createPromise: Promise<bigint> | null = null;

    constructor(cli: EngineCliOptions, deps: EngineClientDeps = {}) {
        this.cli = cli;
        this.openLib = deps.openLib ?? openEngineLib;
        this.libPaths = deps.libPaths ?? resolveEngineLibPaths();
        this.warn = deps.warn ?? ((line: string) => process.stderr.write(line + "\n"));
    }

    // Replaces the chat-config engine fields (file key `mcp`); undefined clears
    // them. CLI flags always win over these (see createConfig).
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
        let detail = "unknown error";
        let cause: unknown;
        for (const path of this.libPaths) {
            try {
                this.lib = this.openLib(path);
                return;
            } catch (err) {
                detail = err instanceof Error ? err.message : String(err);
                cause = err;
            }
        }
        throw new Error(
            `mcp: cannot load engine library (tried: ${this.libPaths.join(", ")}): ${detail}`,
            { cause },
        );
    }

    // Registry descriptors only — no dlopen, no engine create.
    async listTools(): Promise<McpToolDescriptor[]> {
        return kTools.map((tool: McpTool) => ({
            name: tool.name,
            description: tool.description,
            inputSchema: tool.inputSchema,
        }));
    }

    // The engine config JSON: {config_file, overrides}. Spread order gives the
    // precedence app CLI > chat-config mcp.* > SETR_CONFIG/--config file >
    // built-in defaults (the config FILE is resolved engine-side from
    // config_file; chat-config mcp.* and the CLI land as overrides).
    createConfig(): string {
        const cfg = this.engineCfg;
        const overrides: Record<string, unknown> = { db_path: this.cli.dbPath };
        if (cfg !== undefined) {
            for (const [camel, value] of Object.entries(cfg)) {
                // cfg is EngineConfig-typed, so every key is in the map — no
                // fallback: an unmapped field is a compile error (a silently
                // ignored override would drop the setting).
                if (value !== undefined) {
                    overrides[kEngineCfgToSnake[camel as keyof EngineConfig]] = value;
                }
            }
        }
        // CLI fields override the chat-config fields; llm_api_key comes only
        // from --llm-api-key (the maintenance key env SETR_LLM_API_KEY is read
        // engine-side).
        const cli = this.cli;
        const cliOverrides: Record<string, unknown> = {};
        if (cli.modelPath !== undefined) cliOverrides.model_path = cli.modelPath;
        if (cli.vocabPath !== undefined) cliOverrides.vocab_path = cli.vocabPath;
        if (cli.llmBaseUrl !== undefined) cliOverrides.llm_base_url = cli.llmBaseUrl;
        if (cli.llmModel !== undefined) cliOverrides.llm_model = cli.llmModel;
        if (cli.llmApiKey !== undefined) cliOverrides.llm_api_key = cli.llmApiKey;
        if (cli.llmTimeoutS !== undefined) cliOverrides.llm_timeout_s = cli.llmTimeoutS;
        if (cli.beta !== undefined) cliOverrides.beta = cli.beta;
        if (cli.tau !== undefined) cliOverrides.tau = cli.tau;
        if (cli.defaultBudget !== undefined) cliOverrides.default_budget = cli.defaultBudget;
        if (cli.maxConcurrency !== undefined) cliOverrides.max_concurrency = cli.maxConcurrency;
        if (cli.contextWindow !== undefined) cliOverrides.context_window = cli.contextWindow;
        return JSON.stringify({
            config_file: this.cli.configPath ?? "",
            overrides: { ...overrides, ...cliOverrides },
        });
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
            text = lib.setrEngineCreate(this.createConfig());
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

    // Destroys the engine and resets the lifecycle; safe anytime (the db is
    // current between worker drains; worker.stop() drops queued mutations —
    // parity with the old process kill). A later start() re-runs dlopen.
    //
    // INVARIANT this relies on (chat reconfigure calls it fire-and-forget, while
    // a turn may hold a live engine): the handle/createPromise clears below are
    // only correct because no `await` can be interleaved between ensureEngine()
    // and doCreate's `this.handle = ...` assignment — doCreate's single await is
    // this.start(), and doStart's body is synchronous (a loop of dlopen calls
    // that either returns or throws), so it settles within the same microtask
    // chain. If doStart ever gains a genuinely async step, doCreate can resume
    // AFTER this method ran and set this.handle on a client that is supposed to
    // be closed, leaking that engine until the next close(); a generation guard
    // (or awaiting in-flight creates here) becomes required at that point.
    async close(): Promise<void> {
        const handle = this.handle;
        this.handle = null;
        this.createPromise = null;
        this.startPromise = null;
        if (handle !== null && this.lib !== null) {
            this.lib.setrEngineDestroy(handle);
        }
    }
}
