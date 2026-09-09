// JSON-RPC 2.0 protocol tests for the TS MCP layer — the bun mirror of the C++
// protocol suite tests/mcp/protocol_test.cpp (deleted in the merge — ADR-0026).
// Groups, request strings, and semantic assertions mirror the C++ file
// 1:1; the fake tool zoo is the same fixture (echo + noargs + four throwing
// handlers). The C++ duplicate-registration group has no TS analogue: kTools is
// a static array, no dynamic registration exists.
//
// Every error assertion also pins the message text: the JSON-RPC 2.0 standard
// strings ("Parse error", "Invalid Request", "Method not found",
// "Invalid params", "Internal error") are contract, never paraphrased.
//
// A few responses additionally pin the FULL wire bytes (kGolden* constants,
// produced by the C++ implementation's nlohmann dumps) — the TS serializer
// (protocol.ts dump()) must be byte-identical to the C++ binary.

import { describe, expect, test } from "bun:test";

import {
    kInternalError,
    kInvalidParams,
    kInvalidRequest,
    kMethodNotFound,
    kParseError,
    McpProtocolServer,
    type ToolRunner,
    ToolCallError,
    serveStdio,
} from "../../src/mcp/protocol.ts";
import type { McpTool } from "../../src/mcp/registry.ts";

// ---------------------------------------------------------------------------
// Narrowing helpers for parsed JSON responses
// ---------------------------------------------------------------------------

function obj(value: unknown, what: string): Record<string, unknown> {
    if (typeof value !== "object" || value === null || Array.isArray(value)) {
        throw new Error(`expected ${what} to be a JSON object`);
    }
    // Guarded boundary cast: typeof/Array.isArray narrowing is the whole shape
    // check these parsed-JSON reads need.
    return value as Record<string, unknown>;
}

function arr(value: unknown, what: string): unknown[] {
    if (!Array.isArray(value)) {
        throw new Error(`expected ${what} to be a JSON array`);
    }
    return value;
}

// ---------------------------------------------------------------------------
// Fixture: a server with the fake tool zoo (mirror of protocol_test.cpp
// make_server)
// ---------------------------------------------------------------------------

const kFixtureInfo = { name: "setr-mcp-test", version: "0.0.0" };

const kFixtureTools: McpTool[] = [
    {
        name: "echo",
        description: "Echoes the prompt back.",
        inputSchema: {
            type: "object",
            properties: { prompt: { type: "string" }, budget: { type: "integer" } },
            required: ["prompt"],
        },
    },
    {
        name: "noargs",
        description: "Takes no arguments.",
        inputSchema: { type: "object", properties: {} },
    },
    {
        name: "throws-invalid",
        description: "Throws std::invalid_argument.",
        inputSchema: { type: "object", properties: {} },
    },
    {
        name: "throws-runtime",
        description: "Throws std::runtime_error.",
        inputSchema: { type: "object", properties: {} },
    },
    {
        name: "throws-logic",
        description: "Throws std::logic_error.",
        inputSchema: { type: "object", properties: {} },
    },
    {
        name: "throws-unexpected",
        description: "Throws an undocumented exception type.",
        inputSchema: { type: "object", properties: {} },
    },
];

// The runner replicates the C++ fixture handlers: echo echoes the validated
// prompt; the throwing handlers cover the documented exception mapping
// (allowlisted Error -> isError tool result with the message as text;
// ToolCallError(-32603) -> protocol Internal error, the C++ non-allowlist
// path).
function makeRunner(): ToolRunner {
    return {
        async callTool(name, args) {
            if (name === "echo") {
                const prompt = obj(args, "echo arguments").prompt;
                if (typeof prompt !== "string") {
                    throw new Error("echo: prompt must be a string");
                }
                return { text: prompt, isError: false };
            }
            if (name === "noargs") return { text: "noargs-ok", isError: false };
            if (name === "throws-invalid") throw new Error("boom-invalid");
            if (name === "throws-runtime") throw new Error("boom-runtime");
            if (name === "throws-logic") throw new Error("boom-logic");
            if (name === "throws-unexpected")
                throw new ToolCallError(kInternalError, "Internal error");
            throw new Error(`unexpected tool name: ${name}`);
        },
    };
}

function makeServer(): McpProtocolServer {
    return new McpProtocolServer(kFixtureInfo, kFixtureTools, makeRunner());
}

// ---------------------------------------------------------------------------
// Harness helpers
// ---------------------------------------------------------------------------

// Sends one raw line and parses the response; asserts a response was produced.
async function send(server: McpProtocolServer, line: string): Promise<Record<string, unknown>> {
    const response = await server.handleLine(line);
    expect(response).not.toBeNull();
    return obj(JSON.parse(response!), "response");
}

// Sends one raw line and asserts NO response (notification silence).
async function sendSilence(server: McpProtocolServer, line: string): Promise<void> {
    expect(await server.handleLine(line)).toBeNull();
}

// Asserts the response is an error object with the pinned message text.
function expectError(response: Record<string, unknown>, code: number, message: string): void {
    expect(response).toHaveProperty("error");
    expect(response).not.toHaveProperty("result");
    const error = obj(response.error, "error");
    expect(error.code).toBe(code);
    expect(error.message).toBe(message);
}

// Asserts the response is a success result.
function expectResult(response: Record<string, unknown>): void {
    expect(response).toHaveProperty("result");
    expect(response).not.toHaveProperty("error");
}

// The single text content block of a tool result (content[0].text).
function resultText(response: Record<string, unknown>): unknown {
    const result = obj(response.result, "result");
    const content = arr(result.content, "result.content");
    expect(content).toHaveLength(1);
    const block = obj(content[0], "result.content[0]");
    expect(block.type).toBe("text");
    return block.text;
}

// ---------------------------------------------------------------------------
// Byte-parity goldens — the C++ implementation's exact wire bytes for the same
// requests (nlohmann dumps: keys sorted lexicographically at every level).
// ---------------------------------------------------------------------------

const kGoldenInitId7 =
    '{"id":7,"jsonrpc":"2.0","result":{"capabilities":{"tools":{}},"protocolVersion":"2025-06-18","serverInfo":{"name":"setr-mcp-test","version":"0.0.0"}}}';
const kGoldenPingStringId = '{"id":"abc","jsonrpc":"2.0","result":{}}';
const kGoldenEchoId42 =
    '{"id":42,"jsonrpc":"2.0","result":{"content":[{"text":"hello world","type":"text"}]}}';
const kGoldenIsErrorId14 =
    '{"id":14,"jsonrpc":"2.0","result":{"content":[{"text":"boom-invalid","type":"text"}],"isError":true}}';
const kGoldenEmptyLineError =
    '{"error":{"code":-32700,"message":"Parse error"},"id":null,"jsonrpc":"2.0"}';
const kGoldenInvalidParamsId29 =
    '{"error":{"code":-32602,"message":"Invalid params"},"id":29,"jsonrpc":"2.0"}';
const kGoldenInternalErrorId17 =
    '{"error":{"code":-32603,"message":"Internal error"},"id":17,"jsonrpc":"2.0"}';

// ---------------------------------------------------------------------------
// (a) initialize handshake + version negotiation
// ---------------------------------------------------------------------------

describe("(a) initialize handshake + version negotiation", () => {
    test("well-formed initialize: negotiated version, capabilities, serverInfo, id echo", async () => {
        const server = makeServer();
        const line =
            '{"jsonrpc":"2.0","id":7,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}';
        const response = await send(server, line);
        expectResult(response);
        const result = obj(response.result, "result");
        expect(result.protocolVersion).toBe("2025-06-18");
        expect(result.capabilities).toEqual({ tools: {} });
        const serverInfo = obj(result.serverInfo, "serverInfo");
        expect(serverInfo.name).toBe("setr-mcp-test");
        expect(serverInfo.version).toBe("0.0.0");
        expect(response.id).toBe(7);
        // Byte parity with the C++ wire.
        expect(await server.handleLine(line)).toBe(kGoldenInitId7);
    });

    test("unsupported requested version is answered with the server's version, no error", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":8,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}',
        );
        expectResult(response);
        expect(obj(response.result, "result").protocolVersion).toBe("2025-06-18");
        expect(response.id).toBe(8);
    });

    test("missing protocolVersion is -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":9,"method":"initialize","params":{}}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("non-object params are -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":10,"method":"initialize","params":[]}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });
});

// ---------------------------------------------------------------------------
// (b) notifications are silent; ping; tools/list
// ---------------------------------------------------------------------------

describe("(b) notifications are silent; ping; tools/list", () => {
    test("the initialized notification must never produce a response", async () => {
        await sendSilence(makeServer(), '{"jsonrpc":"2.0","method":"notifications/initialized"}');
    });

    test("ping returns an empty result object with the string id echoed", async () => {
        const server = makeServer();
        const line = '{"jsonrpc":"2.0","id":"abc","method":"ping"}';
        const response = await send(server, line);
        expectResult(response);
        expect(response.result).toEqual({});
        expect(response.id).toBe("abc");
        expect(await server.handleLine(line)).toBe(kGoldenPingStringId);
    });

    test("a non-conforming (object) id still dispatches but is answered with id null", async () => {
        const server = makeServer();
        const response = await send(server, '{"jsonrpc":"2.0","id":{"a":1},"method":"ping"}');
        expectResult(response);
        expect(response.id).toBeNull();
    });

    test("tools/list: every registered tool in registration order, no nextCursor", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":11,"method":"tools/list","params":{"cursor":"abc"}}',
        );
        expectResult(response);
        const result = obj(response.result, "result");
        expect(result).not.toHaveProperty("nextCursor");
        const tools = arr(result.tools, "result.tools");
        expect(tools).toHaveLength(6);
        const echo = obj(tools[0], "tools[0]");
        expect(echo.name).toBe("echo");
        expect(echo.description).toBe("Echoes the prompt back.");
        const inputSchema = obj(echo.inputSchema, "echo inputSchema");
        expect(inputSchema.type).toBe("object");
        expect(inputSchema.required).toEqual(["prompt"]);
        expect(obj(tools[1], "tools[1]").name).toBe("noargs");
    });
});

// ---------------------------------------------------------------------------
// (c) tools/call: success paths, id echoing, isError wrapping
// ---------------------------------------------------------------------------

describe("(c) tools/call: success paths, id echoing, isError wrapping", () => {
    test("numeric id echo + text content wrapping", async () => {
        const server = makeServer();
        const line =
            '{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":"hello world"}}}';
        const response = await send(server, line);
        expectResult(response);
        expect(response.id).toBe(42);
        expect(resultText(response)).toBe("hello world");
        expect(response.result).not.toHaveProperty("isError");
        expect(await server.handleLine(line)).toBe(kGoldenEchoId42);
    });

    test("string id echo", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":"req-1","method":"tools/call","params":{"name":"echo","arguments":{"prompt":"again"}}}',
        );
        expectResult(response);
        expect(response.id).toBe("req-1");
        expect(resultText(response)).toBe("again");
    });

    test("a tool with no declared properties dispatches with arguments absent", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"noargs"}}',
        );
        expectResult(response);
        expect(resultText(response)).toBe("noargs-ok");
    });

    test("allowlisted handler exceptions become isError tool results with the text", async () => {
        const server = makeServer();
        const invalidLine =
            '{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"throws-invalid"}}';
        const invalid = await send(server, invalidLine);
        expectResult(invalid);
        expect(obj(invalid.result, "result").isError).toBe(true);
        expect(resultText(invalid)).toBe("boom-invalid");
        expect(await server.handleLine(invalidLine)).toBe(kGoldenIsErrorId14);

        const runtime = await send(
            server,
            '{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"throws-runtime"}}',
        );
        expectResult(runtime);
        expect(obj(runtime.result, "result").isError).toBe(true);
        expect(resultText(runtime)).toBe("boom-runtime");

        const logic = await send(
            server,
            '{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"throws-logic"}}',
        );
        expectResult(logic);
        expect(obj(logic.result, "result").isError).toBe(true);
        expect(resultText(logic)).toBe("boom-logic");
    });

    test("an undocumented exception type is a -32603 Internal error with the id echoed", async () => {
        const server = makeServer();
        const line =
            '{"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"throws-unexpected"}}';
        const response = await send(server, line);
        expectError(response, kInternalError, "Internal error");
        expect(response.id).toBe(17);
        expect(await server.handleLine(line)).toBe(kGoldenInternalErrorId17);
    });
});

// ---------------------------------------------------------------------------
// (d) tools/call: dispatch-layer validation (-32602) and unknown tool (-32601)
// ---------------------------------------------------------------------------

describe("(d) tools/call: dispatch-layer validation and unknown tool", () => {
    test("unknown tool name is -32601 Method not found", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"nope","arguments":{}}}',
        );
        expectError(response, kMethodNotFound, "Method not found");
    });

    test("name missing is -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"arguments":{}}}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("name not a string is -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":42,"arguments":{}}}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("params non-object (array) is -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":23,"method":"tools/call","params":[]}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("params absent entirely is -32602", async () => {
        const server = makeServer();
        const response = await send(server, '{"jsonrpc":"2.0","id":24,"method":"tools/call"}');
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("arguments non-object is -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":25,"method":"tools/call","params":{"name":"echo","arguments":"x"}}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("missing required prompt is -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":26,"method":"tools/call","params":{"name":"echo","arguments":{}}}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("wrong-typed prompt (integer where string required) is -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":27,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":42}}}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("wrong-typed budget (string where integer required) is -32602", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":28,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":"p","budget":"lots"}}}',
        );
        expectError(response, kInvalidParams, "Invalid params");
    });

    test("a fractional number is not an integer in the JSON-Schema subset -32602", async () => {
        const server = makeServer();
        const line =
            '{"jsonrpc":"2.0","id":29,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":"p","budget":3.5}}}';
        const response = await send(server, line);
        expectError(response, kInvalidParams, "Invalid params");
        expect(await server.handleLine(line)).toBe(kGoldenInvalidParamsId29);
    });

    test("extra unknown properties are ignored: a valid call still runs", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":30,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":"p","foo":1,"bar":"x"}}}',
        );
        expectResult(response);
        expect(resultText(response)).toBe("p");
    });
});

// ---------------------------------------------------------------------------
// (e) method dispatch: unknown methods, malformed requests, notifications
// ---------------------------------------------------------------------------

describe("(e) method dispatch", () => {
    test("unknown method with id is -32601 with the id echoed", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":31,"method":"bogus/method","params":{}}',
        );
        expectError(response, kMethodNotFound, "Method not found");
        expect(response.id).toBe(31);
    });

    test("notifications/initialized sent as a request is -32601", async () => {
        const server = makeServer();
        const response = await send(
            server,
            '{"jsonrpc":"2.0","id":32,"method":"notifications/initialized"}',
        );
        expectError(response, kMethodNotFound, "Method not found");
    });

    test("id-less known method (ping as a notification) produces no response", async () => {
        await sendSilence(makeServer(), '{"jsonrpc":"2.0","method":"ping"}');
    });

    test("id-less unknown method produces no response", async () => {
        await sendSilence(makeServer(), '{"jsonrpc":"2.0","method":"bogus/method"}');
    });
});

// ---------------------------------------------------------------------------
// (f) guard-clause order: the -32600 / -32700 family with id null
// ---------------------------------------------------------------------------

describe("(f) guard-clause order", () => {
    test("missing method is -32600 with id null, even with a present id", async () => {
        const server = makeServer();
        const response = await send(server, '{"jsonrpc":"2.0","id":1}');
        expectError(response, kInvalidRequest, "Invalid Request");
        expect(response.id).toBeNull();
    });

    test("non-string method is -32600 with id null", async () => {
        const server = makeServer();
        const response = await send(server, '{"jsonrpc":"2.0","id":2,"method":42}');
        expectError(response, kInvalidRequest, "Invalid Request");
        expect(response.id).toBeNull();
    });

    test("malformed JSON is -32700 with id null", async () => {
        const server = makeServer();
        const response = await send(server, '{"jsonrpc":"2.0",');
        expectError(response, kParseError, "Parse error");
        expect(response.id).toBeNull();
    });

    test("non-object JSON is -32600 with id null", async () => {
        const server = makeServer();
        const response = await send(server, "[1, 2, 3]");
        expectError(response, kInvalidRequest, "Invalid Request");
        expect(response.id).toBeNull();
    });

    test('jsonrpc "1.0" is -32600 with id null', async () => {
        const server = makeServer();
        const response = await send(server, '{"jsonrpc":"1.0","id":3,"method":"ping"}');
        expectError(response, kInvalidRequest, "Invalid Request");
        expect(response.id).toBeNull();
    });

    test("missing jsonrpc member is -32600", async () => {
        const server = makeServer();
        const response = await send(server, '{"id":3,"method":"ping"}');
        expectError(response, kInvalidRequest, "Invalid Request");
        expect(response.id).toBeNull();
    });

    test("an empty line is a parse error with id null (direct callers see the error)", async () => {
        const server = makeServer();
        const response = await send(server, "");
        expectError(response, kParseError, "Parse error");
        expect(response.id).toBeNull();
        expect(await server.handleLine("")).toBe(kGoldenEmptyLineError);
    });
});

// ---------------------------------------------------------------------------
// (g) serveStdio transport: CRLF tolerance, blank-line skipping, EOF
// ---------------------------------------------------------------------------

describe("(g) serveStdio round trip", () => {
    test("exactly the two ping responses; notification and blank line produce nothing; EOF ends", async () => {
        const server = makeServer();
        const input = (async function* (): AsyncIterableIterator<Uint8Array> {
            const encoder = new TextEncoder();
            yield encoder.encode('{"jsonrpc":"2.0","id":1,"method":"ping"}\r\n');
            yield encoder.encode('{"jsonrpc":"2.0","method":"notifications/initialized"}\n');
            yield encoder.encode("\n");
            yield encoder.encode('{"jsonrpc":"2.0","id":"x","method":"ping"}\n');
        })();
        const writes: string[] = [];
        await serveStdio(server, { input, output: { write: (s: string) => writes.push(s) } });
        const out = writes.join("");
        expect(out).toBe(
            '{"id":1,"jsonrpc":"2.0","result":{}}\n{"id":"x","jsonrpc":"2.0","result":{}}\n',
        );
        expect(out.includes("\r")).toBe(false);
    });
});
