// EngineClient unit tests — the FFI loader is an injected seam, so bun test
// NEVER dlopens the real engine library (real-lib behavior is verified
// end-to-end with the lib guaranteed present). These pin the pure logic: lib
// path resolution, EngineCliOptions mapping, createConfig JSON shape +
// precedence, lazy create, engine-result -> ToolResult mapping, and the
// verbatim error texts.

import { describe, expect, test } from "bun:test";
import { suffix } from "bun:ffi";

import type { Options } from "../../src/cli.ts";
import {
    EngineClient,
    engineCliFromOptions,
    kNullResultPointerMessage,
    resolveEngineLibPaths,
    type EngineLibSymbols,
} from "../../src/mcp/engine.ts";
import { kTools } from "../../src/mcp/registry.ts";

interface FakeEngineLib extends EngineLibSymbols {
    creates: number;
    calls: Array<{ op: string; argsJson: string }>;
    /** The handles observed per call, in call order (precision assertions). */
    handles: unknown[];
    destroys: number;
}

function makeFakeLib(overrides: Partial<EngineLibSymbols> = {}): FakeEngineLib {
    // The default handlers count invocations AND honor the per-test overrides
    // (chained, so an overridden create/call still ticks the counters).
    const customCreate = overrides.setrEngineCreate;
    const customCall = overrides.setrEngineCall;
    const lib: FakeEngineLib = {
        creates: 0,
        calls: [],
        handles: [],
        destroys: 0,
        setrEngineCreate(configJson: string): string {
            lib.creates += 1;
            if (customCreate !== undefined) return customCreate(configJson);
            return JSON.stringify({ ok: true, handle: "42", warnings: [] });
        },
        setrEngineCall(handle: bigint, op: string, argsJson: string): string {
            lib.calls.push({ op, argsJson });
            lib.handles.push(handle);
            if (customCall !== undefined) return customCall(handle, op, argsJson);
            return JSON.stringify({ ok: true, content: `ran ${op}`, isError: false });
        },
        setrEngineDestroy(): void {
            lib.destroys += 1;
        },
    };
    return lib;
}

interface EngineTestEnv {
    client: EngineClient;
    lib: FakeEngineLib;
    libPaths: string[];
    warnings: string[];
}

function makeClient(overrides: Partial<EngineLibSymbols> = {}): EngineTestEnv {
    const lib = makeFakeLib(overrides);
    const libPaths = ["fake-lib.so"];
    const warnings: string[] = [];
    const client = new EngineClient(
        { dbPath: "/tmp/test.db" },
        {
            openLib: (path: string) => {
                if (path !== libPaths[0]) throw new Error(`no lib at ${path}`);
                return lib;
            },
            libPaths,
            warn: (line: string) => warnings.push(line),
        },
    );
    return { client, lib, libPaths, warnings };
}

describe("resolveEngineLibPaths", () => {
    test("SETR_ENGINE_LIB (non-empty) wins; empty counts as not given", () => {
        expect(resolveEngineLibPaths("/repo", { SETR_ENGINE_LIB: "/x/custom.so" })).toEqual([
            "/x/custom.so",
        ]);
        expect(resolveEngineLibPaths("/repo", { SETR_ENGINE_LIB: "" })).toEqual([
            `/repo/build-release/apps/server/native/libsetr-engine.${suffix}`,
            `/repo/build/apps/server/native/libsetr-engine.${suffix}`,
        ]);
        expect(resolveEngineLibPaths("/repo", {})).toEqual([
            `/repo/build-release/apps/server/native/libsetr-engine.${suffix}`,
            `/repo/build/apps/server/native/libsetr-engine.${suffix}`,
        ]);
    });

    test("the Release-tree lib is preferred over the Debug-tree lib when both exist", () => {
        const [release, debug] = resolveEngineLibPaths("/repo", {});
        // A Debug-tree lib is ASan-instrumented and unusable under bun
        // (ADR-0026 §8), so it is the fallback, never the default.
        expect(release).toBe(`/repo/build-release/apps/server/native/libsetr-engine.${suffix}`);
        expect(debug).toBe(`/repo/build/apps/server/native/libsetr-engine.${suffix}`);
    });
});

function kOptions(overrides: Partial<Options> = {}): Options {
    return {
        dbPath: "x.db",
        flat: false,
        json: false,
        fullVectors: false,
        truncate: 60,
        help: false,
        host: false,
        mcp: false,
        inspect: false,
        port: 8123,
        openBrowser: true,
        chat: false,
        ...overrides,
    };
}

describe("engineCliFromOptions", () => {
    test("maps only the given engine fields; dbPath always set", () => {
        expect(
            engineCliFromOptions(kOptions({ llmBaseUrl: "http://llm", defaultBudget: 4096 })),
        ).toEqual({
            dbPath: "x.db",
            llmBaseUrl: "http://llm",
            defaultBudget: 4096,
        });
        expect(engineCliFromOptions(kOptions())).toEqual({ dbPath: "x.db" });
    });
});

describe("createConfig — JSON shape and precedence", () => {
    test("app CLI > chat-config mcp.* ; db_path always; config_file from --config", () => {
        const { client } = makeClient();
        client.updateEngineConfig({
            model: "cfg-model",
            llmBaseUrl: "http://cfg",
            beta: 0.5,
            defaultBudget: 512,
        });
        const doc = JSON.parse(client.createConfig()) as {
            config_file: string;
            overrides: Record<string, unknown>;
        };
        expect(doc.config_file).toBe("");
        expect(doc.overrides).toEqual({
            db_path: "/tmp/test.db",
            model_path: "cfg-model",
            llm_base_url: "http://cfg",
            beta: 0.5,
            default_budget: 512,
        });
    });

    test("CLI fields override the chat-config fields; llm_api_key only from the CLI", () => {
        const lib = makeFakeLib();
        const client = new EngineClient(
            { dbPath: "/tmp/test.db", llmBaseUrl: "http://cli", llmApiKey: "sk-cli" },
            { openLib: () => lib, libPaths: ["fake-lib.so"] },
        );
        client.updateEngineConfig({ llmBaseUrl: "http://cfg", llmModel: "cfg-model" });
        const doc = JSON.parse(client.createConfig()) as {
            overrides: Record<string, unknown>;
        };
        expect(doc.overrides.llm_base_url).toBe("http://cli");
        expect(doc.overrides.llm_model).toBe("cfg-model");
        expect(doc.overrides.llm_api_key).toBe("sk-cli");
    });

    test("config_file carries --config; updateEngineConfig(undefined) clears the cfg fields", () => {
        const lib = makeFakeLib();
        const client = new EngineClient(
            { dbPath: "/tmp/test.db", configPath: "/cfg/engine.json" },
            { openLib: () => lib, libPaths: ["fake-lib.so"] },
        );
        client.updateEngineConfig({ defaultBudget: 77 });
        const doc = JSON.parse(client.createConfig()) as {
            config_file: string;
            overrides: Record<string, unknown>;
        };
        expect(doc.config_file).toBe("/cfg/engine.json");
        client.updateEngineConfig(undefined);
        const cleared = JSON.parse(client.createConfig()) as {
            overrides: Record<string, unknown>;
        };
        expect(cleared.overrides).toEqual({ db_path: "/tmp/test.db" });
    });
});

describe("EngineClient lifecycle and mapping", () => {
    test("listTools returns the registry descriptors without loading anything", async () => {
        const { client, lib } = makeClient();
        const tools = await client.listTools();
        expect(tools.map((tool) => tool.name)).toEqual(kTools.map((tool) => tool.name));
        expect(lib.creates).toBe(0);
        expect(client.connected).toBe(false);
    });

    test("engine create is lazy: first callTool creates once; close destroys and allows recreate", async () => {
        const { client, lib } = makeClient();
        const first = await client.callTool("stats", {});
        expect(lib.creates).toBe(1);
        expect(lib.calls).toEqual([{ op: "stats", argsJson: "{}" }]);
        expect(client.connected).toBe(true);
        expect(first).toEqual({ content: "ran stats", isError: false });
        await client.callTool("insert", { assertion: "x" });
        expect(lib.creates).toBe(1); // no second create
        expect(lib.calls).toEqual([
            { op: "stats", argsJson: "{}" },
            { op: "insert", argsJson: '{"assertion":"x"}' },
        ]);
        await client.close();
        expect(lib.destroys).toBe(1);
        expect(client.connected).toBe(false);
        await client.callTool("stats", {});
        expect(lib.creates).toBe(2);
    });

    test("ok mapping carries content and isError; engineRunner is the unwrapped ToolRunner face", async () => {
        const { client } = makeClient({
            setrEngineCall: () =>
                JSON.stringify({ ok: true, content: "stats: nodes=3", isError: true }),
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
        const { client } = makeClient({
            setrEngineCall: () => JSON.stringify({ ok: false, kind: "handler", text: "boom" }),
        });
        const result = await client.engineRunner.callTool("stats", {});
        expect(result).toEqual({ text: "boom", isError: true });
        expect(await client.callTool("stats", {})).toEqual({ content: "boom", isError: true });
    });

    test('kind "internal" and invalid call JSON throw ToolCallError(-32603) in the runner; chat face wraps', async () => {
        const { client } = makeClient({
            setrEngineCall: () => JSON.stringify({ ok: false, kind: "internal" }),
        });
        await expect(client.engineRunner.callTool("stats", {})).rejects.toMatchObject({
            name: "ToolCallError",
            code: -32603,
            message: "Internal error",
        });
        await expect(client.callTool("stats", {})).rejects.toThrow(
            "mcp: tool call failed: Internal error",
        );
    });

    test("invalid-JSON lib response maps to Internal error on the call path", async () => {
        const { client } = makeClient({ setrEngineCall: () => "{not json" });
        await expect(client.callTool("stats", {})).rejects.toThrow(
            "mcp: tool call failed: Internal error",
        );
    });

    test("unknown tool and invalid arguments fail before any engine create", async () => {
        const { client, lib } = makeClient();
        await expect(client.callTool("nope", {})).rejects.toThrow(
            "mcp: tool call failed: Method not found",
        );
        await expect(client.callTool("retrieve", { prompt: 42 })).rejects.toThrow(
            "mcp: tool call failed: Invalid params",
        );
        expect(lib.creates).toBe(0);
    });

    test("create failure throws the verbatim engine-failed-to-start text", async () => {
        const { client } = makeClient({
            setrEngineCreate: () =>
                JSON.stringify({ ok: false, error: 'config file /x: unknown key "mcp.command"' }),
        });
        await expect(client.callTool("stats", {})).rejects.toThrow(
            'mcp: engine failed to start: config file /x: unknown key "mcp.command"',
        );
    });

    test("create warnings print through the warn seam as setr-server: warning lines", async () => {
        const { client, warnings } = makeClient({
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
        const { client } = makeClient();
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
        const { client, lib } = makeClient({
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
        const { client } = makeClient({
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
        const { client } = makeClient({
            setrEngineCreate: () => {
                throw new Error(kNullResultPointerMessage);
            },
        });
        await expect(client.create()).rejects.toThrow(
            `mcp: engine failed to start: ${kNullResultPointerMessage}`,
        );
        // call: the same failure on the tool path is an internal tool error.
        const onCall = makeClient({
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

    test("eager create() (the mcp-role boot) creates the engine and reports warnings", async () => {
        const { client, lib, warnings } = makeClient({
            setrEngineCreate: () => JSON.stringify({ ok: true, handle: "9", warnings: ["w"] }),
        });
        await client.start();
        await client.create();
        expect(lib.creates).toBe(1);
        expect(client.connected).toBe(true);
        expect(warnings).toEqual(["setr-server: warning: w"]);
    });
});
