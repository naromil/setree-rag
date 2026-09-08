// Minimal newline-delimited JSON-RPC 2.0 echo server used by mcp_client.test.ts
// as the REAL subprocess. One JSON line in -> one JSON line out; exits when
// stdin closes.
export {};

const decoder = new TextDecoder();
const encoder = new TextEncoder();
const kMethodNotFound = { code: -32601, message: "Method not found" };
const kInitializeResult = {
    protocolVersion: "2025-06-18",
    capabilities: { tools: {} },
    serverInfo: { name: "echo", version: "0.0.1" },
};
const kEchoTool = {
    name: "echo",
    description: "Echoes its arguments back as JSON text.",
    inputSchema: { type: "object", properties: {}, additionalProperties: true },
};
let pending = "";

function write(body: object): void {
    process.stdout.write(encoder.encode(JSON.stringify(body) + "\n"));
}

for await (const chunk of Bun.stdin.stream()) {
    pending += decoder.decode(chunk as Uint8Array, { stream: true });
    for (;;) {
        const nl = pending.indexOf("\n");
        if (nl < 0) break;
        const line = pending.slice(0, nl);
        pending = pending.slice(nl + 1);
        if (line.trim() === "") continue;
        let msg: Record<string, unknown>;
        try {
            msg = JSON.parse(line);
        } catch {
            continue;
        }
        const id = msg["id"];
        const method = msg["method"];
        const params = (msg["params"] ?? {}) as Record<string, unknown>;
        if (id === undefined || id === null) continue; // notification: no reply
        if (method === "initialize") {
            write({ jsonrpc: "2.0", id, result: kInitializeResult });
        } else if (method === "ping") {
            write({ jsonrpc: "2.0", id, result: {} });
        } else if (method === "tools/list") {
            write({ jsonrpc: "2.0", id, result: { tools: [kEchoTool] } });
        } else if (method === "tools/call") {
            // Mirror mcp_server.cpp: an unknown tool name inside tools/call is
            // -32601 Method not found (find_tool miss), not an isError result.
            if (params["name"] !== "echo") {
                write({ jsonrpc: "2.0", id, error: kMethodNotFound });
            } else {
                write({
                    jsonrpc: "2.0",
                    id,
                    result: {
                        content: [
                            { type: "text", text: JSON.stringify(params["arguments"] ?? {}) },
                        ],
                        isError: false,
                    },
                });
            }
        } else {
            write({ jsonrpc: "2.0", id, error: kMethodNotFound });
        }
    }
}
