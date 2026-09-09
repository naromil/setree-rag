// Faithful TS port of the C++ MCP protocol state machine that lived in
// libs/mcp (deleted in the merge — ADR-0026). Guard-chain order, pinned
// messages, validation semantics, and wire bytes mirror the C++
// implementation 1:1: every response line is serialized with dump(), which
// emits nlohmann-ordered JSON (object keys sorted lexicographically at every
// level — nlohmann's std::map default), so protocol output is byte-identical
// to the C++ server's.
//
// The server knows NOTHING about trees, embedders, stores, or LLMs — tools are
// injected as a static McpTool[] (the registry) and the runner is the
// engine-backed executor (EngineClient in production; fakes in tests).

import type { McpTool } from "./registry.ts";
import type { ToolResult } from "./types.ts";
import { readLines } from "./types.ts";

// The single protocol version this server speaks (MCP 2025-06-18 revision). The
// supported set is EXACTLY this one version: initialize negotiation always
// answers with it.
const kSupportedProtocolVersion = "2025-06-18";

// Pinned JSON-RPC 2.0 error message texts (spec §5.1) — contract, never
// paraphrased.
const kParseErrorMessage = "Parse error";
const kInvalidRequestMessage = "Invalid Request";
const kMethodNotFoundMessage = "Method not found";
const kInvalidParamsMessage = "Invalid params";

// JSON-RPC 2.0 error codes (spec §5.1) — the only codes this server emits
// (public mirrors of the C++ header's inline constexpr constants; -32603 is
// raised by runners via ToolCallError). Every error object carries the pinned
// standard message text for its code; the texts are never paraphrased.
export const kParseError = -32700; // malformed JSON, or an empty line
export const kInvalidRequest = -32600; // not an object / wrong jsonrpc / no method
export const kMethodNotFound = -32601; // unknown method or unknown tool name
export const kInvalidParams = -32602; // params shape or schema-type violations
export const kInternalError = -32603; // a runner failure outside the allowlist

// A JSON-RPC error raised by the dispatch/validation layer (and by runners for
// protocol-level failures): handleLine renders it as an error response carrying
// its code and message. Runner errors that are NOT ToolCallError become isError
// tool results (the C++ allowlist path).
export class ToolCallError extends Error {
    readonly code: number;

    constructor(code: number, message: string) {
        super(message);
        this.name = "ToolCallError";
        this.code = code;
    }
}

// The engine-backed tool executor. Receives the VALIDATED `arguments` object:
// the dispatch layer has already checked object-ness, property types, and
// required fields against the tool's input schema. The runner performs ONLY
// semantic checks and returns an isError ToolResult for handler-level
// rejections.
export interface ToolRunner {
    callTool(name: string, args: unknown): Promise<ToolResult>;
}

function isJsonObject(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}

// Recursively rebuilds plain JSON data with every object's keys sorted
// lexicographically — the order nlohmann::json (std::map object storage) dumps.
function canonicalize(value: unknown): unknown {
    if (Array.isArray(value)) return value.map(canonicalize);
    if (isJsonObject(value)) {
        const out: Record<string, unknown> = {};
        for (const key of Object.keys(value).sort()) {
            out[key] = canonicalize(value[key]);
        }
        return out;
    }
    return value;
}

// nlohmann-dump parity serializer: compact JSON with sorted keys at every
// level, byte-identical to the C++ server's result_line/error_line output for
// the same data.
export function dump(value: unknown): string {
    return JSON.stringify(canonicalize(value));
}

function errorLine(code: number, message: string, id: unknown): string {
    return dump({ jsonrpc: "2.0", error: { code, message }, id });
}

function resultLine(result: unknown, id: unknown): string {
    return dump({ jsonrpc: "2.0", result, id });
}

function toolResultPayload(result: ToolResult): unknown {
    const payload: Record<string, unknown> = { content: [{ type: "text", text: result.text }] };
    if (result.isError) {
        payload.isError = true;
    }
    return payload;
}

// The JSON-Schema-subset type check performed at the dispatch boundary
// (Parse-Don't-Validate): `args` must be an object whose present properties
// match the schema's declared types and whose required fields are all present.
// NO range checks happen here — `minimum` is advisory, and the handler owns the
// semantic checks. Unknown extra properties are ignored; a schema without a
// type constraint never rejects. Throws ToolCallError(-32602) on violation.
export function validateArguments(schema: unknown, args: unknown): void {
    if (!isJsonObject(args)) {
        throw new ToolCallError(kInvalidParams, kInvalidParamsMessage);
    }
    const required = isJsonObject(schema) ? schema.required : undefined;
    if (Array.isArray(required)) {
        for (const name of required) {
            if (typeof name !== "string" || !Object.hasOwn(args, name)) {
                throw new ToolCallError(kInvalidParams, kInvalidParamsMessage);
            }
        }
    }
    const properties = isJsonObject(schema) ? schema.properties : undefined;
    if (!isJsonObject(properties)) {
        return; // no declared properties: nothing to type-check
    }
    for (const [key, value] of Object.entries(args)) {
        const property = properties[key];
        if (property === undefined) {
            continue; // unknown extra properties are ignored
        }
        if (!matchesSchemaType(value, property)) {
            throw new ToolCallError(kInvalidParams, kInvalidParamsMessage);
        }
    }
}

function matchesSchemaType(value: unknown, property: unknown): boolean {
    if (!isJsonObject(property)) {
        return true;
    }
    const type = property.type;
    if (typeof type !== "string") {
        return true; // a schema without a type constraint never rejects
    }
    switch (type) {
        case "string":
            return typeof value === "string";
        case "integer":
            return Number.isInteger(value);
        case "number":
            return typeof value === "number";
        case "boolean":
            return typeof value === "boolean";
        case "object":
            return isJsonObject(value);
        case "array":
            return Array.isArray(value);
        default:
            return true; // an unknown schema type imposes no constraint
    }
}

// Shared dispatch used by BOTH the protocol server and the chat adapter (Phase
// 5): looks up the tool (unknown name -> ToolCallError(-32601)), validates the
// arguments against its input schema (-32602), then awaits the runner. A
// generic Error thrown by the runner propagates as-is (handleLine renders it as
// an isError tool result — the C++ allowlist path).
export async function runTool(
    tools: McpTool[],
    runner: ToolRunner,
    name: string,
    args: unknown,
): Promise<ToolResult> {
    const tool = tools.find((candidate) => candidate.name === name);
    if (tool === undefined) {
        throw new ToolCallError(kMethodNotFound, kMethodNotFoundMessage);
    }
    validateArguments(tool.inputSchema, args);
    return await runner.callTool(name, args);
}

// A protocol-pure JSON-RPC 2.0 server for the MCP stdio transport.
//
// The server speaks EXACTLY one protocol version: "2025-06-18". On `initialize`
// it answers ANY string protocolVersion with its own supported version, per the
// spec's negotiation — only a missing or non-string protocolVersion is -32602
// Invalid params. Capabilities are `{"tools": {}}`.
//
// Built-in methods:
//   * initialize            — protocolVersion negotiation + serverInfo handshake
//   * notifications/initialized — notification only; as a request -> -32601
//   * ping                  — result {}
//   * tools/list            — the injected tools (single page; cursor ignored,
//                             nextCursor intentionally omitted)
//   * tools/call            — dispatch to the runner
//
// Handler exceptions: a ToolCallError carries its own code/message as a JSON-RPC
// error; ANY other runner Error becomes an isError tool result carrying the
// exception text.
//
// Error-object id: guard-clause failures (parse error / invalid request: empty
// line, unparseable JSON, non-object, wrong jsonrpc, missing/non-string method)
// carry id null per JSON-RPC 2.0 §5.1; dispatch failures echo the request id
// (string or number — a non-conforming id is answered with id null).
export class McpProtocolServer {
    private readonly info: { name: string; version: string };
    private readonly tools: McpTool[];
    private readonly runner: ToolRunner;

    constructor(info: { name: string; version: string }, tools: McpTool[], runner: ToolRunner) {
        this.info = info;
        this.tools = tools;
        this.runner = runner;
    }

    // Processes ONE newline-delimited protocol message and returns the response
    // line, or null for notifications/ignored messages (a message without an
    // `id` is a notification and is NEVER answered, even for unknown methods).
    //
    // Guard-clause order (JSON-RPC 2.0 §5.1, each failure -> the pinned error):
    //   empty line          -> -32700 (id null)
    //   unparseable JSON    -> -32700 (id null)
    //   non-object          -> -32600 (id null)
    //   jsonrpc != "2.0"    -> -32600 (id null)
    //   method missing/non-string -> -32600 (id null)
    //   no id               -> notification: return null
    //   then dispatch (initialize / notifications/initialized / ping /
    //     tools/list / tools/call / unknown method with id -> -32601)
    async handleLine(line: string): Promise<string | null> {
        if (line === "") {
            return errorLine(kParseError, kParseErrorMessage, null);
        }

        let request: unknown;
        try {
            request = JSON.parse(line);
        } catch {
            return errorLine(kParseError, kParseErrorMessage, null);
        }

        if (!isJsonObject(request)) {
            return errorLine(kInvalidRequest, kInvalidRequestMessage, null);
        }
        if (request.jsonrpc !== "2.0") {
            return errorLine(kInvalidRequest, kInvalidRequestMessage, null);
        }
        if (typeof request.method !== "string") {
            return errorLine(kInvalidRequest, kInvalidRequestMessage, null);
        }
        if (!Object.hasOwn(request, "id")) {
            return null; // notification: never respond, even for unknown methods
        }
        // JSON-RPC §5.1: an id, when present, MUST be a String, Number, or Null.
        // A non-conforming id (object/array/boolean) cannot be echoed: the
        // request still dispatches, but the response carries id null.
        let requestId: unknown = request.id;
        if (typeof requestId !== "string" && typeof requestId !== "number" && requestId !== null) {
            requestId = null;
        }

        // Dispatch. The request is now trusted enough to echo its id in responses.
        const method = request.method;
        if (method === "initialize") {
            return this.handleInitialize(request, requestId);
        }
        if (method === "notifications/initialized") {
            // A notification method invoked as a request: unknown method.
            return errorLine(kMethodNotFound, kMethodNotFoundMessage, requestId);
        }
        if (method === "ping") {
            return resultLine({}, requestId);
        }
        if (method === "tools/list") {
            return this.handleToolsList(requestId);
        }
        if (method === "tools/call") {
            return await this.handleToolsCall(request, requestId);
        }
        return errorLine(kMethodNotFound, kMethodNotFoundMessage, requestId);
    }

    private handleInitialize(request: Record<string, unknown>, id: unknown): string {
        // Version negotiation per the MCP spec: the client requests a version;
        // the server responds with the version IT supports. A missing or
        // non-string protocolVersion is an invalid initialize request (-32602);
        // any other requested version is answered with the server's own
        // supported version — the client is expected to switch to it.
        const params = request.params;
        if (!isJsonObject(params) || typeof params.protocolVersion !== "string") {
            return errorLine(kInvalidParams, kInvalidParamsMessage, id);
        }
        return resultLine(
            {
                protocolVersion: kSupportedProtocolVersion,
                capabilities: { tools: {} },
                serverInfo: { name: this.info.name, version: this.info.version },
            },
            id,
        );
    }

    private handleToolsList(id: unknown): string {
        // Single page by design: the cursor (if any) is ignored and nextCursor
        // is intentionally omitted — the v0 tool surface is exactly kTools.
        return resultLine(
            {
                tools: this.tools.map((tool) => ({
                    name: tool.name,
                    description: tool.description,
                    inputSchema: tool.inputSchema,
                })),
            },
            id,
        );
    }

    private async handleToolsCall(request: Record<string, unknown>, id: unknown): Promise<string> {
        // SINGLE-OWNER argument validation: the protocol layer owns the
        // shape/type checks; the runner owns the semantic checks. Failures here
        // are -32602.
        const params = request.params;
        if (!isJsonObject(params)) {
            return errorLine(kInvalidParams, kInvalidParamsMessage, id);
        }
        if (typeof params.name !== "string") {
            return errorLine(kInvalidParams, kInvalidParamsMessage, id);
        }
        // An absent `arguments` member means an empty object (a tool with no
        // arguments). Present-but-non-object is rejected by validateArguments.
        const args = Object.hasOwn(params, "arguments") ? params.arguments : {};
        try {
            const result = await runTool(this.tools, this.runner, params.name, args);
            return resultLine(toolResultPayload(result), id);
        } catch (err) {
            if (err instanceof ToolCallError) {
                return errorLine(err.code, err.message, id);
            }
            // Any other runner Error becomes an isError tool result carrying its
            // message (the C++ allowlist path: invalid_argument / runtime_error /
            // logic_error -> isError; ToolCallError(-32603) is how a runner
            // reports an undocumented failure instead).
            const text = err instanceof Error ? err.message : String(err);
            return resultLine(toolResultPayload({ text, isError: true }), id);
        }
    }
}

// Serves `server` over a newline-delimited stdio transport until EOF: readLines
// splits the byte stream, strips a trailing '\r' (CRLF tolerance), and skips
// empty lines (a direct handleLine("") caller still gets the -32700 parse
// error; the transport treats blank lines as noise). Every non-null response is
// written followed by '\n'; the function returns on EOF.
export async function serveStdio(
    server: McpProtocolServer,
    opts: { input: AsyncIterable<Uint8Array>; output: { write(s: string): void } },
): Promise<void> {
    for await (const line of readLines(opts.input)) {
        const response = await server.handleLine(line);
        if (response !== null) {
            opts.output.write(response + "\n");
        }
    }
}
