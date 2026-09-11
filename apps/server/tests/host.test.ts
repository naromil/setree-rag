// HTTP contract tests for the loopback host (src/host.ts, ADR-0016/ADR-0025).
// The server binds an ephemeral port (--port 0) and each test drives it with
// fetch, so nothing here depends on a fixed port or on a real database: the
// snapshot is a hand-built Inspection and the reload is injected.
//
// Covered: the pinned 400 messages, the 404 fallback for unknown paths and
// non-GET/POST, the full-vector node cap, /api/json's full=0|1|other handling,
// a throwing reload keeping the old snapshot (500), and the unconfigured-chat
// route set.

import { describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { createUnconfiguredChatHost, type ChatHostDeps } from "../src/chat/agent.ts";
import { startHostServer, type HostHandle } from "../src/host.ts";
import type { Inspection, NodeInfo } from "../src/inspect.ts";

const kAppRoot = join(import.meta.dir, "..");
const kPublicDir = join(kAppRoot, "public");

function mkNode(id: number, partial: Partial<NodeInfo> = {}): NodeInfo {
    return {
        id,
        text: `node ${id}`,
        isLeaf: true,
        loss: 0,
        fidelityNorm: 0,
        faithfulness: 100,
        subtreeDepth: 0,
        arity: 0,
        depth: 0,
        parent: null,
        childIds: [],
        fidelity: [],
        embeddingDim: 0,
        embedding: [],
        embeddingHead: [],
        ...partial,
    };
}

// Two-level tree: internal 0 with leaves 1 and 2.
function mkInspection(): Inspection {
    const nodes = [
        mkNode(0, { isLeaf: false, childIds: [1, 2], arity: 2, subtreeDepth: 1 }),
        mkNode(1, {
            depth: 1,
            parent: 0,
            fidelity: [0.5, 0.25],
            embedding: [1, 0],
            embeddingHead: [1, 0],
            embeddingDim: 2,
        }),
        mkNode(2, { depth: 1, parent: 0 }),
    ];
    return {
        nodes,
        rootId: 0,
        nodeCount: nodes.length,
        leafCount: 2,
        internalCount: 1,
        maxDepth: 1,
        maxArity: 2,
        warnings: [],
    };
}

interface HostEnv {
    handle: HostHandle;
    /** Node counts the reload closure will produce, in call order. */
    reloadResults: number[];
    reloadCount: () => number;
}

// A genuinely n-node snapshot (internal root 0 + n-1 leaves), so a size-gated
// route is exercised against a fixture whose nodes.length agrees with its
// nodeCount. Every leaf carries a 2-dim embedding, so ?full=1 has vectors to
// render.
function mkSizedInspection(n: number): Inspection {
    const childIds = Array.from({ length: n - 1 }, (_, i) => i + 1);
    const nodes = [mkNode(0, { isLeaf: false, childIds, arity: n - 1, subtreeDepth: 1 })];
    for (const id of childIds) {
        nodes.push(
            mkNode(id, {
                depth: 1,
                parent: 0,
                embedding: [1, 0],
                embeddingHead: [1, 0],
                embeddingDim: 2,
            }),
        );
    }
    return {
        nodes,
        rootId: 0,
        nodeCount: n,
        leafCount: n - 1,
        internalCount: 1,
        maxDepth: 1,
        maxArity: n - 1,
        warnings: [],
    };
}

// Starts the host on an ephemeral port; the reload closure returns a fresh
// snapshot with the next node count, or throws when it is negative.
//
// The default chat host is unconfigured and writes nothing, but its config path
// is still per-run unique: `bun test` runs files concurrently, and a fixed
// /tmp name would collide the moment a test saves through the default.
function withHost(
    body: (env: HostEnv, base: string) => Promise<void>,
    initial: Inspection = mkInspection(),
    chat = createUnconfiguredChatHost(
        { dbPath: "/tmp/unused.db" },
        join(tmpdir(), `setr-host-test-${process.pid}-${Math.random().toString(36).slice(2)}.json`),
    ),
): Promise<void> {
    const reloadResults = [3];
    let calls = 0;
    const handle = startHostServer(
        initial,
        { port: 0 },
        () => {
            const next = reloadResults[calls++] ?? 3;
            if (next < 0) {
                throw new Error("store is gone");
            }
            const snapshot = mkInspection();
            return { ...snapshot, nodeCount: next };
        },
        kPublicDir,
        chat,
    );
    return body({ handle, reloadResults, reloadCount: () => calls }, handle.url).finally(() => {
        handle.stop();
    });
}

// Reads one member of a parsed JSON body without trusting its shape (an
// unknown member reads as undefined — the route contracts only define a few).
function field(value: unknown, key: string): unknown {
    if (typeof value !== "object" || value === null) {
        return undefined;
    }
    const hit = Object.entries(value).find(([name]) => name === key);
    return hit?.[1];
}

// A configured chat host with no engine or LLM behind it: enough to exercise
// the route-level checks (the turn body is answered, so /api/chat/turn reaches
// its 400 validation instead of the unconfigured 404).
function fakeConfiguredChat(): ChatHostDeps {
    return {
        status: () => ({ enabled: true, configured: true, connected: false, tools: [] }),
        tools: () => Promise.resolve([]),
        transcript: () => [],
        turn: () => Promise.resolve([]),
        reset: () => {},
        stop: () => {},
        manualTool: () => Promise.resolve({ kind: "error" as const, text: "unused" }),
        config: () => ({
            configured: true as const,
            cfg: {
                llm: {
                    baseUrl: "http://127.0.0.1:1/v1",
                    temperature: 0,
                    maxTokens: 2048,
                    contextWindow: 32768,
                    timeoutS: 600,
                },
                mcp: {},
            },
        }),
        saveConfig: () => Promise.resolve({ ok: true as const }),
        close: () => Promise.resolve(),
    };
}

async function getJson(url: string): Promise<Record<string, unknown>> {
    const res = await fetch(url);
    expect(res.status).toBe(200);
    return await res.json();
}

async function statusAndError(
    url: string,
    method = "GET",
): Promise<{ status: number; error: unknown }> {
    const res = await fetch(url, { method });
    const body: Record<string, unknown> = await res.json();
    return { status: res.status, error: body["error"] };
}

describe("host: stats, root and node routes", () => {
    test("GET /api/stats reports the snapshot meta", async () => {
        await withHost(async (_env, base) => {
            const body = await getJson(`${base}api/stats`);
            expect(body["node_count"]).toBe(3);
            expect(body["leaf_count"]).toBe(2);
            expect(body["internal_count"]).toBe(1);
            expect(body["max_depth"]).toBe(1);
            expect(body["max_arity"]).toBe(2);
            expect(body["root_id"]).toBe(0);
            expect(body["warnings"]).toEqual([]);
        });
    });

    test("GET /api/node/<id> carries no own_embedding unless ?full=1", async () => {
        await withHost(async (_env, base) => {
            const plain = await getJson(`${base}api/node/1`);
            expect(field(plain["node"], "own_embedding")).toBeUndefined();
            expect(field(plain["node"], "embedding_head")).toEqual([1, 0]);
            const full = await getJson(`${base}api/node/1?full=1`);
            expect(field(full["node"], "own_embedding")).toEqual([1, 0]);
        });
    });

    test("GET /api/node/<id>/children returns the child nodes", async () => {
        await withHost(async (_env, base) => {
            const body = await getJson(`${base}api/node/0/children`);
            expect(body["node_id"]).toBe(0);
            const children = body["children"];
            expect(Array.isArray(children)).toBe(true);
            expect(
                (children as Array<Record<string, unknown>>).map((child) => child["id"]),
            ).toEqual([1, 2]);
        });
    });

    test("GET /api/node/<id>/children refuses ?full=1 instead of silently dropping it", async () => {
        // A caller asking for vectors must not read a 200 as "here they are":
        // the list route never carries them, so it says so. Other values keep
        // their old behavior (this route has never validated `full`).
        await withHost(async (_env, base) => {
            expect(await statusAndError(`${base}api/node/0/children?full=1`)).toEqual({
                status: 400,
                error: "full vectors unavailable on the children route",
            });
            const zero = await getJson(`${base}api/node/0/children?full=0`);
            expect((zero["children"] as unknown[]).length).toBe(2);
        });
    });

    test("a non-numeric id is 400 invalid node id; an unknown id is 404", async () => {
        await withHost(async (_env, base) => {
            expect(await statusAndError(`${base}api/node/abc`)).toEqual({
                status: 400,
                error: "invalid node id abc",
            });
            expect(await statusAndError(`${base}api/node/99`)).toEqual({
                status: 404,
                error: "unknown node id 99",
            });
        });
    });
});

describe("host: flat, top and json routes", () => {
    test("GET /api/flat rejects a bad truncate and defaults to 60", async () => {
        await withHost(async (_env, base) => {
            expect(await statusAndError(`${base}api/flat?truncate=-1`)).toEqual({
                status: 400,
                error: "invalid truncate value",
            });
            const body = await getJson(`${base}api/flat`);
            expect(body["truncate"]).toBe(60);
            expect((body["rows"] as unknown[]).length).toBe(3);
        });
    });

    test("GET /api/top pins its two 400 messages and echoes by/n", async () => {
        await withHost(async (_env, base) => {
            expect(await statusAndError(`${base}api/top?n=2`)).toEqual({
                status: 400,
                error: "invalid by value",
            });
            expect(await statusAndError(`${base}api/top?by=loss`)).toEqual({
                status: 400,
                error: "invalid n value",
            });
            expect(await statusAndError(`${base}api/top?by=loss&n=0`)).toEqual({
                status: 400,
                error: "invalid n value",
            });
            const body = await getJson(`${base}api/top?by=faithfulness&n=1`);
            expect(body["by"]).toBe("faithfulness");
            expect(body["n"]).toBe(1);
        });
    });

    test("GET /api/json accepts full=0|1 and rejects anything else", async () => {
        await withHost(async (_env, base) => {
            expect(await statusAndError(`${base}api/json?full=2`)).toEqual({
                status: 400,
                error: "invalid full value",
            });
            const res = await fetch(`${base}api/json?full=0`);
            expect(res.status).toBe(200);
            const body = await res.json();
            expect(body.meta.node_count).toBe(3);
            expect(body.nodes[1].own_embedding).toBeUndefined();
            const full = await fetch(`${base}api/json?full=1`);
            expect(full.status).toBe(200);
            expect((await full.json()).nodes[1].own_embedding).toEqual([1, 0]);
        });
    });

    test("GET /api/json?full=1 is refused above the node cap, served at it", async () => {
        // Exactly at the cap: served, with vectors (the boundary the message
        // names must not be off by one).
        await withHost(async (_env, base) => {
            const res = await fetch(`${base}api/json?full=1`);
            expect(res.status).toBe(200);
            const body = (await res.json()) as {
                nodes: Array<Record<string, unknown>>;
            };
            expect(body.nodes.length).toBe(2000);
            // nodes[0] is the internal root; the leaves carry the vectors.
            expect(body.nodes[1]?.["own_embedding"]).toEqual([1, 0]);
            expect(body.nodes.at(-1)?.["own_embedding"]).toEqual([1, 0]);
        }, mkSizedInspection(2000));
        // One over: refused, while the non-full dump stays available.
        await withHost(async (_env, base) => {
            expect(await statusAndError(`${base}api/json?full=1`)).toEqual({
                status: 400,
                error: "full vectors unavailable above 2000 nodes",
            });
            const res = await fetch(`${base}api/json`);
            expect(res.status).toBe(200);
        }, mkSizedInspection(2001));
    });

    test("a single node keeps its full vectors above the node cap", async () => {
        // The exemption the cap message advertises: /api/node/<id>?full=1 is a
        // one-node render, so it stays available at any tree size.
        await withHost(async (_env, base) => {
            const body = await getJson(`${base}api/node/1?full=1`);
            expect(field(body["node"], "own_embedding")).toEqual([1, 0]);
        }, mkSizedInspection(2001));
    });
});

describe("host: fallbacks, reload and chat routes", () => {
    test("unknown paths and non-GET/POST are 404 not found", async () => {
        await withHost(async (_env, base) => {
            expect(await statusAndError(`${base}api/nope`)).toEqual({
                status: 404,
                error: "not found",
            });
            expect(await statusAndError(`${base}api/stats`, "DELETE")).toEqual({
                status: 404,
                error: "not found",
            });
            expect(await statusAndError(`${base}api/chat/turn`, "PUT")).toEqual({
                status: 404,
                error: "not found",
            });
        });
    });

    test("POST /api/reload swaps the snapshot; a failing reload keeps the old one and answers 500", async () => {
        await withHost(async (env, base) => {
            env.reloadResults.length = 0;
            env.reloadResults.push(7, -1);
            const ok = await fetch(`${base}api/reload`, { method: "POST" });
            expect(ok.status).toBe(200);
            expect(await ok.json()).toEqual({ ok: true });
            expect(field(await getJson(`${base}api/stats`), "node_count")).toBe(7);

            const failed = await fetch(`${base}api/reload`, { method: "POST" });
            expect(failed.status).toBe(500);
            expect(field(await failed.json(), "error")).toBe("store is gone");
            // The failed reload never installed its snapshot.
            expect(field(await getJson(`${base}api/stats`), "node_count")).toBe(7);
            expect(env.reloadCount()).toBe(2);
        });
    });

    test("unconfigured chat: status and transcript answer, turn is 404", async () => {
        await withHost(async (_env, base) => {
            const status = await getJson(`${base}api/chat/status`);
            expect(status["configured"]).toBe(false);
            const transcript = await getJson(`${base}api/chat/transcript`);
            expect(transcript["events"]).toEqual([]);
            expect(await statusAndError(`${base}api/chat/turn`, "POST")).toEqual({
                status: 404,
                error: "chat is not configured",
            });
            expect(await statusAndError(`${base}api/chat/reset`, "POST")).toEqual({
                status: 404,
                error: "chat is not configured",
            });
            expect(await statusAndError(`${base}api/chat/tool`, "POST")).toEqual({
                status: 404,
                error: "chat is not configured",
            });
            // GET /api/chat/config is 404, but the settings-form SAVE is not.
            expect(await statusAndError(`${base}api/chat/config`)).toEqual({
                status: 404,
                error: "chat is not configured",
            });
            expect(await statusAndError(`${base}api/chat/config`, "POST")).toEqual({
                status: 400,
                error: "invalid JSON body",
            });
        });
    });

    test("POST /api/chat/turn without text is 400 missing text", async () => {
        await withHost(
            async (_env, base) => {
                const res = await fetch(`${base}api/chat/turn`, {
                    method: "POST",
                    headers: { "content-type": "application/json" },
                    body: JSON.stringify({}),
                });
                expect(res.status).toBe(400);
                expect(field(await res.json(), "error")).toBe("missing text");
                const bad = await fetch(`${base}api/chat/turn`, {
                    method: "POST",
                    headers: { "content-type": "application/json" },
                    body: "{not json",
                });
                expect(bad.status).toBe(400);
                expect(field(await bad.json(), "error")).toBe("invalid JSON body");
            },
            mkInspection(),
            fakeConfiguredChat(),
        );
    });
});

describe("host: the settings save writes the resolved config path", () => {
    test("an unconfigured host saves to the path it was given, not the default", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-host-chat-"));
        try {
            const configPath = join(dir, "custom-chat.json");
            const chat = createUnconfiguredChatHost({ dbPath: "/tmp/unused.db" }, configPath);
            await withHost(
                async (_env, base) => {
                    const res = await fetch(`${base}api/chat/config`, {
                        method: "POST",
                        headers: { "content-type": "application/json" },
                        body: JSON.stringify({
                            llm: { baseUrl: "http://127.0.0.1:1/v1" },
                            mcp: {},
                        }),
                    });
                    expect(res.status).toBe(200);
                    expect(await res.json()).toEqual({ ok: true });
                    const saved = JSON.parse(await Bun.file(configPath).text()) as {
                        chat: { base_url: string };
                    };
                    expect(saved.chat.base_url).toBe("http://127.0.0.1:1/v1");
                    // The session is live now and reports itself configured.
                    expect(field(await getJson(`${base}api/chat/status`), "configured")).toBe(true);
                },
                mkInspection(),
                chat,
            );
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    });
});
