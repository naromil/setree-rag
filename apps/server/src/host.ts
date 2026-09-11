// Loopback HTTP host for setr-server (Bun implementation).
//
// Serves the static single-page UI from public/ at GET / and the JSON
// inspection API consumed by that page. Binds 127.0.0.1 ONLY via
// Bun.serve({ hostname: "127.0.0.1", ... }) — never 0.0.0.0.
//
// All tree content comes from the core-owned modules: Inspection snapshots
// via loadInspection/loadTree, ranking via topIndices, text truncation via
// truncateText, and node/dump JSON shapes via formatJson (./inspect.ts,
// ./store.ts). This file owns only the HTTP layer: routing, query parsing,
// status codes, and the flat-row projection for /api/flat and /api/top.
//
// Route contract:
//   GET  /                        -> index.html (text/html)
//   GET  /app.js                   -> public/app.js (extracted page script)
//   GET  /styles.css               -> public/styles.css (extracted page styles)
//   GET  /api/stats                -> {node_count, leaf_count, internal_count,
//                                      max_depth, max_arity, root_id, warnings}
//   GET  /api/root                 -> {node} (null when the store is empty)
//   GET  /api/node/<id>            -> {node} (?full=1 adds own_embedding)
//   GET  /api/node/<id>/children   -> {node_id, children[]} (?full=1 is 400 —
//                                      the list route never carries vectors)
//   GET  /api/flat                 -> {truncate, rows[]} (?truncate=N, default 60)
//   GET  /api/top                  -> {by, n, truncate, rows[]}
//                                      (?by=loss|fidelity|faithfulness, ?n>=1)
//   GET  /api/json                 -> format_json dump (?full=1|0|absent;
//                                      ?full=1 is 400 above the node cap)
//   POST /api/reload               -> re-reads the DB via reload(); {ok:true}
//   GET  /api/chat/status          -> {enabled, configured, connected, tools[]} (always 200)
//   GET  /api/chat/transcript      -> {events[]} (always 200)
//   GET  /api/chat/config          -> {ok:true, config} (404 when unconfigured)
//   POST /api/chat/turn            -> {text} to {events[]} (400 without text;
//                                      a concurrent turn is a 200 error event)
//   POST /api/chat/reset|stop      -> {ok:true}
//   POST /api/chat/tool            -> {name, arguments?} to {event} (unknown tool is a 200 error event)
//   POST /api/chat/config          -> validates+saves mode-0600 ({ok:true}; 400 on errors)
// Unconfigured chat routes (except status/transcript/config-save) are 404 "chat is not configured".
// Anything else (unknown paths, POST elsewhere, DELETE/PUT/...) is 404 with
// {"error":"not found"} — this API defines no 405. Bad params are 400 with
// the documented messages; a throwing reload keeps the old snapshot and
// answers 500.
//
// Deliberate departures from the original C++ host (documented):
// - No kMaxConnections 503 cap: Bun.serve multiplexes connections on its own
//   event loop instead of the C++ thread-per-connection model, so the hard
//   cap has no meaningful analogue. Overload surfaces as OS-level backpressure.
// - No malformed-request 400 path: HTTP parsing is Bun's job; an unparsable
//   request never reaches the fetch handler.
// - Snapshot swap is a plain reassignment: JS runs the handler and the reload
//   on one thread, so a reload can never tear a request mid-handler (the C++
//   mutex exists for its handler threads; there are none here).
// - Query parsing takes the first occurrence of each name and ignores
//   unknown params; it percent-decodes names and values (URLSearchParams
//   semantics) — equivalent for every value this API accepts (decimal ints,
//   loss|fidelity|faithfulness, 0|1).
// - Row/node payloads are re-serialized with JSON.stringify while /api/json
//   serves the core formatJson string verbatim: whole-number doubles render
//   without the C++ ".0" suffix on the row routes (same parsed value).

import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
    formatJson,
    nodeToJson,
    topIndices,
    truncateText,
    type Inspection,
    type TopBy,
} from "./inspect.ts";
import { type ChatHostDeps } from "./chat/agent.ts";
import { type ChatConfig } from "./chat/config.ts";

/** Re-reads the DB into a fresh in-memory snapshot. Throws on store errors. */
export type LoadInspection = () => Inspection;

export interface HostOptions {
    port: number;
}

export interface HostHandle {
    /** The port actually bound (supports --port 0 for an ephemeral port). */
    port: number;
    url: string;
    stop: () => void;
    currentSnapshot: () => Inspection;
}

const kDefaultTruncate = 60;

// Upper bound for GET /api/json?full=1 (see routeJsonDump). Documented in
// apps/server/README.md.
const kMaxFullVectorNodes = 2000;
const kFullVectorCapMessage = `full vectors unavailable above ${kMaxFullVectorNodes} nodes`;
// The children route is a LIST route and never carries full vectors; asking is
// refused rather than silently ignored (see routeNode).
const kChildFullVectorMessage = "full vectors unavailable on the children route";

const kJsonHeaders = {
    "content-type": "application/json; charset=utf-8",
    "x-content-type-options": "nosniff",
};

function json(status: number, body: unknown): Response {
    return new Response(JSON.stringify(body), { status, headers: kJsonHeaders });
}

function error(status: number, message: string): Response {
    return json(status, { error: message });
}

function notFound(): Response {
    return error(404, "not found");
}

// Canonical decimal size parser (parse_uint semantics): rejects empty text,
// leading +/- signs, trailing garbage, overflow, and values below min_value.
export function parseUint(text: string, minValue: number): number | null {
    if (text.length === 0 || text[0] === "-" || text[0] === "+") return null;
    if (!/^[0-9]+$/.test(text)) return null;
    const value = Number(text);
    if (!Number.isSafeInteger(value) || value < minValue) return null;
    return value;
}

// Parsed JSON body, or the 400 Response when the body is not JSON.
async function jsonBody(req: Request): Promise<{ body: unknown } | { response: Response }> {
    try {
        return { body: await req.json() };
    } catch {
        return { response: error(400, "invalid JSON body") };
    }
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}
function firstQuery(rawQuery: string, name: string): string | null {
    if (rawQuery.length === 0) return null;
    for (const pair of rawQuery.split("&")) {
        if (pair.length === 0) continue;
        const eq = pair.indexOf("=");
        const key = eq === -1 ? pair : pair.slice(0, eq);
        let decodedKey: string;
        try {
            decodedKey = decodeURIComponent(key.replace(/\+/g, " "));
        } catch {
            decodedKey = key;
        }
        if (decodedKey !== name) continue;
        const raw = eq === -1 ? "" : pair.slice(eq + 1);
        try {
            return decodeURIComponent(raw.replace(/\+/g, " "));
        } catch {
            return raw;
        }
    }
    return null;
}

function loadPublicAssets(publicDir: string): { html: string; js: string; css: string } {
    return {
        html: readFileSync(join(publicDir, "index.html"), "utf8"),
        js: readFileSync(join(publicDir, "app.js"), "utf8"),
        css: readFileSync(join(publicDir, "styles.css"), "utf8"),
    };
}

// The node object for one id through the core nodeToJson seam — the same
// fields the CLI renders, so the server and the CLI cannot drift apart.
function nodeObject(ins: Inspection, id: number, fullVectors: boolean): Record<string, unknown> {
    const found = ins.nodes.find((info) => info.id === id);
    if (found === undefined) {
        throw new Error(`unknown node id ${id}`);
    }
    return nodeToJson(found, fullVectors);
}

// One flat row in the documented row_json shape, projected from the core
// NodeInfo with the core truncator. Keys are inserted in sorted order (what a
// per-row Object.keys().sort() used to produce), so the re-serialized row
// bytes keep the C++ key order without a sort per row.
function rowObject(info: Inspection["nodes"][number], truncate: number): Record<string, unknown> {
    return {
        arity: info.arity,
        depth: info.depth,
        faithfulness: info.faithfulness,
        fidelity_norm: info.fidelityNorm,
        id: info.id,
        loss: info.loss,
        text: truncateText(info.text, truncate),
        type: info.isLeaf ? "leaf" : "internal",
    };
}

/** Starts the loopback host. Throws on bind failure, naming the port. */
export function startHostServer(
    initial: Inspection,
    opts: HostOptions,
    reload: LoadInspection,
    publicDir = join(import.meta.dir, "..", "public"),
    chat: ChatHostDeps,
): HostHandle {
    let current = initial;
    const assets = loadPublicAssets(publicDir);

    function routeNode(idText: string, childrenRoute: boolean, rawQuery: string): Response {
        const id = parseUint(idText, 0);
        if (id === null) return error(400, `invalid node id ${idText}`);
        const found = current.nodes.find((info) => info.id === id);
        if (found === undefined) return error(404, `unknown node id ${id}`);
        if (childrenRoute) {
            // The children payload is a LIST of node objects, so full vectors
            // here would be the same unbounded cost shape the /api/json cap
            // guards (and no consumer wants them): asking for them is refused
            // instead of silently dropped, mirroring how /api/json refuses the
            // one request it cannot serve. Anything else (absent, "0", other
            // values) behaves exactly as before — this route never validated
            // `full`, unlike /api/json.
            const full = firstQuery(rawQuery, "full");
            if (full === "1") {
                return error(400, kChildFullVectorMessage);
            }
            // Node objects for every child through the same formatJson seam
            // (own_embedding only on the single-node route, ?full=1).
            // One id→node map per request so fanout stays O(n), not O(n²).
            const byId = new Map(current.nodes.map((info) => [info.id, info] as const));
            const children = found.childIds.map((childId) => {
                const child = byId.get(childId);
                if (child === undefined) throw new Error(`unknown node id ${childId}`);
                return nodeToJson(child, false);
            });
            return json(200, { node_id: id, children });
        }
        const full = firstQuery(rawQuery, "full");
        // No full vectors on the plain node route unless ?full=1 — matches
        // route_node (only "1" opts in; anything else behaves as absent).
        return json(200, { node: nodeObject(current, id, full === "1") });
    }

    function routeFlat(rawQuery: string): Response {
        const truncateValue = firstQuery(rawQuery, "truncate");
        let truncate = kDefaultTruncate;
        if (truncateValue !== null) {
            const parsed = parseUint(truncateValue, 0);
            if (parsed === null) return error(400, "invalid truncate value");
            truncate = parsed;
        }
        return json(200, {
            truncate,
            rows: current.nodes.map((info) => rowObject(info, truncate)),
        });
    }

    function routeTop(rawQuery: string): Response {
        const byValue = firstQuery(rawQuery, "by");
        if (byValue !== "loss" && byValue !== "fidelity" && byValue !== "faithfulness") {
            return error(400, "invalid by value");
        }
        const by: TopBy = byValue;
        const nValue = firstQuery(rawQuery, "n");
        if (nValue === null) return error(400, "invalid n value");
        const n = parseUint(nValue, 1);
        if (n === null) return error(400, "invalid n value");
        const truncateValue = firstQuery(rawQuery, "truncate");
        let truncate = kDefaultTruncate;
        if (truncateValue !== null) {
            const parsed = parseUint(truncateValue, 0);
            if (parsed === null) return error(400, "invalid truncate value");
            truncate = parsed;
        }
        const rows = topIndices(current, by, n).map((index) =>
            rowObject(current.nodes[index]!, truncate),
        );
        return json(200, { by: byValue, n, truncate, rows });
    }

    function routeJsonDump(rawQuery: string): Response {
        const fullValue = firstQuery(rawQuery, "full");
        let fullVectors = false;
        if (fullValue !== null) {
            if (fullValue === "1") fullVectors = true;
            else if (fullValue !== "0") return error(400, "invalid full value");
        }
        // Full vectors are bounded: the dump renders every float through the
        // nlohmann-parity formatter, so a big store costs minutes and gigabytes
        // inside this handler (and the host is single-threaded). Single-node
        // full vectors stay available through /api/node/<id>?full=1.
        if (fullVectors && current.nodeCount > kMaxFullVectorNodes) {
            return error(400, kFullVectorCapMessage);
        }
        // Byte-identical to the CLI's --json output: the same seam, same dump.
        return new Response(formatJson(current, fullVectors, undefined), {
            status: 200,
            headers: kJsonHeaders,
        });
    }

    let server: ReturnType<typeof Bun.serve>;
    try {
        server = Bun.serve({
            hostname: "127.0.0.1",
            port: opts.port,
            async fetch(req) {
                try {
                    const url = new URL(req.url);
                    const path = url.pathname;
                    const rawQuery = url.search.length > 0 ? url.search.slice(1) : "";
                    if (req.method === "POST") {
                        if (path === "/api/reload") {
                            try {
                                current = reload();
                            } catch (e) {
                                // The old snapshot is kept: the swap never ran.
                                return error(
                                    500,
                                    e instanceof Error ? e.message : "internal error",
                                );
                            }
                            return json(200, { ok: true });
                        }
                        if (path === "/api/chat/turn") {
                            if (!chat.config().configured) {
                                return error(404, "chat is not configured");
                            }
                            const parsed = await jsonBody(req);
                            if ("response" in parsed) return parsed.response;
                            const text = isRecord(parsed.body) ? parsed.body["text"] : undefined;
                            if (typeof text !== "string") return error(400, "missing text");
                            return json(200, { events: await chat.turn(text) });
                        }
                        if (path === "/api/chat/reset") {
                            if (!chat.config().configured) {
                                return error(404, "chat is not configured");
                            }
                            chat.reset();
                            return json(200, { ok: true });
                        }
                        if (path === "/api/chat/stop") {
                            if (!chat.config().configured) {
                                return error(404, "chat is not configured");
                            }
                            chat.stop();
                            return json(200, { ok: true });
                        }
                        if (path === "/api/chat/tool") {
                            if (!chat.config().configured) {
                                return error(404, "chat is not configured");
                            }
                            const parsed = await jsonBody(req);
                            if ("response" in parsed) return parsed.response;
                            const name = isRecord(parsed.body) ? parsed.body["name"] : undefined;
                            if (typeof name !== "string") return error(400, "missing name");
                            const rawArgs = isRecord(parsed.body)
                                ? parsed.body["arguments"]
                                : undefined;
                            let args: Record<string, unknown> = {};
                            if (rawArgs !== undefined) {
                                if (!isRecord(rawArgs)) {
                                    return error(400, "arguments must be a JSON object");
                                }
                                args = rawArgs;
                            }
                            return json(200, { event: await chat.manualTool(name, args) });
                        }
                        if (path === "/api/chat/config") {
                            const parsed = await jsonBody(req);
                            if ("response" in parsed) return parsed.response;
                            const result = await chat.saveConfig(parsed.body as ChatConfig);
                            if (!result.ok) return json(400, result);
                            return json(200, { ok: true });
                        }
                        return notFound();
                    }
                    if (req.method !== "GET") return notFound();
                    if (path === "/") {
                        return new Response(assets.html, {
                            status: 200,
                            headers: {
                                "content-type": "text/html; charset=utf-8",
                                "x-content-type-options": "nosniff",
                            },
                        });
                    }
                    if (path === "/app.js") {
                        return new Response(assets.js, {
                            status: 200,
                            headers: {
                                "content-type": "text/javascript; charset=utf-8",
                                "x-content-type-options": "nosniff",
                            },
                        });
                    }
                    if (path === "/styles.css") {
                        return new Response(assets.css, {
                            status: 200,
                            headers: {
                                "content-type": "text/css; charset=utf-8",
                                "x-content-type-options": "nosniff",
                            },
                        });
                    }
                    if (path === "/api/stats") {
                        return json(200, {
                            node_count: current.nodeCount,
                            leaf_count: current.leafCount,
                            internal_count: current.internalCount,
                            max_depth: current.maxDepth,
                            max_arity: current.maxArity,
                            root_id: current.rootId,
                            warnings: [...current.warnings],
                        });
                    }
                    if (path === "/api/root") {
                        const root = current.nodes.find((info) => info.id === current.rootId);
                        return json(200, {
                            node:
                                current.nodeCount === 0 || root === undefined
                                    ? null
                                    : nodeObject(current, root.id, false),
                        });
                    }
                    if (path === "/api/chat/status") {
                        const base = chat.status();
                        if (!base.configured) return json(200, base);
                        // Fresh sessions have not created the engine yet, so
                        // the tool list is the registry cache until the first
                        // turn. Ensure-start here so the manual tool runner
                        // lists tools immediately; a start failure falls back
                        // to the cached (possibly empty) list and surfaces on
                        // next use.
                        try {
                            const tools = await chat.tools();
                            return json(200, { ...chat.status(), tools });
                        } catch {
                            return json(200, base);
                        }
                    }
                    if (path === "/api/chat/transcript") {
                        return json(200, { events: chat.transcript() });
                    }
                    if (path === "/api/chat/config") {
                        const chatCfg = chat.config();
                        if (!chatCfg.configured) {
                            return json(404, { ok: false, error: "chat is not configured" });
                        }
                        return json(200, { ok: true, config: chatCfg.cfg });
                    }
                    if (path === "/api/flat") return routeFlat(rawQuery);
                    if (path === "/api/top") return routeTop(rawQuery);
                    if (path === "/api/json") return routeJsonDump(rawQuery);
                    const nodePrefix = "/api/node/";
                    if (path.startsWith(nodePrefix)) {
                        let idText = path.slice(nodePrefix.length);
                        const childrenSuffix = "/children";
                        let childrenRoute = false;
                        if (idText.endsWith(childrenSuffix)) {
                            childrenRoute = true;
                            idText = idText.slice(0, -childrenSuffix.length);
                        }
                        return routeNode(idText, childrenRoute, rawQuery);
                    }
                    return notFound();
                } catch (e) {
                    return error(500, e instanceof Error ? e.message : "internal error");
                }
            },
        });
    } catch (e) {
        // Bare message: the CLI entry owns the `setr-server: ` prefix (and the
        // exit code), exactly like the boot errors.
        throw new Error(
            `cannot bind 127.0.0.1:${opts.port} (${e instanceof Error ? e.message : String(e)}) — try --port 0`,
            { cause: e },
        );
    }
    return {
        port: server.port ?? opts.port,
        url: `http://127.0.0.1:${server.port}/`,
        stop: () => server.stop(),
        currentSnapshot: () => current,
    };
}
