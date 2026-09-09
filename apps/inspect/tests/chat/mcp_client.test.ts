// Wire tests against the REAL echo subprocess (actual stdio pipes): spawn,
// handshake, tools/list, tools/call round trip, error mapping, and death.

import { describe, expect, test } from "bun:test";
import { join } from "node:path";

import { McpClient, readLines, type McpProcess } from "../../src/chat/mcp_client.ts";

function echoConfig(): { command: string; args: string[]; initTimeoutS: number } {
    return {
        command: process.execPath,
        args: ["run", join(import.meta.dir, "mcp_echo_server.ts")],
        initTimeoutS: 10,
    };
}

describe("readLines", () => {
    test("splits chunks on newlines and strips CR", async () => {
        const chunks = [
            new TextEncoder().encode('{"a":1}\r\n{"b'),
            new TextEncoder().encode('":2}\npartial'),
        ];
        const lines: string[] = [];
        for await (const line of readLines(
            (async function* (): AsyncIterableIterator<Uint8Array> {
                yield* chunks;
            })(),
        )) {
            lines.push(line);
        }
        expect(lines).toEqual(['{"a":1}', '{"b":2}', "partial"]);
    });
});

describe("McpClient against mcp_echo_server.ts", () => {
    test("start + listTools returns the echo descriptor", async () => {
        const client = new McpClient(echoConfig());
        try {
            await client.start();
            const tools = await client.listTools();
            expect(tools).toEqual([
                {
                    name: "echo",
                    description: "Echoes its arguments back as JSON text.",
                    inputSchema: { type: "object", properties: {}, additionalProperties: true },
                },
            ]);
            expect(client.connected).toBe(true);
        } finally {
            await client.close();
        }
    });

    test("callTool echoes arguments verbatim", async () => {
        const client = new McpClient(echoConfig());
        try {
            await client.start();
            const res = await client.callTool("echo", { n: 3, tag: "x" });
            expect(res).toEqual({ content: '{"n":3,"tag":"x"}', isError: false });
            // Empty arguments serialize as {}.
            const empty = await client.callTool("echo", {});
            expect(empty.content).toBe("{}");
        } finally {
            await client.close();
        }
    });

    test("second start() is idempotent and close() is safe twice", async () => {
        const client = new McpClient(echoConfig());
        await client.start();
        await client.start();
        expect(client.connected).toBe(true);
        await client.close();
        await client.close();
        expect(client.connected).toBe(false);
    });

    test("unknown tool maps the -32601 error", async () => {
        const client = new McpClient(echoConfig());
        try {
            await client.start();
            await expect(client.callTool("nope", {})).rejects.toThrow(
                "mcp: tool call failed: Method not found",
            );
        } finally {
            await client.close();
        }
    });

    test("process exiting immediately reports server exited (code 0)", async () => {
        const client = new McpClient({ command: "true", args: [], initTimeoutS: 10 });
        await expect(client.start()).rejects.toThrow("mcp: server exited unexpectedly (code 0)");
        await client.close();
    });

    test("spawn failure reports cannot spawn", async () => {
        const client = new McpClient({
            command: "/nonexistent/setr-no-such-binary",
            args: [],
            initTimeoutS: 5,
        });
        await expect(client.start()).rejects.toThrow(
            /mcp: cannot spawn \/nonexistent\/setr-no-such-binary: /,
        );
        await client.close();
    });

    test("initialize timeout fires with cfg.initTimeoutS", async () => {
        // A server that never answers: stdout stays silent, process never exits.
        const { promise: never, resolve } = Promise.withResolvers<number>();
        const silent: McpProcess = {
            stdin: { write() {}, end() {} },
            stdout: new ReadableStream<Uint8Array>().values(),
            stderr: new ReadableStream<Uint8Array>().values(),
            kill: () => resolve(0),
            exited: never,
        };
        const client = new McpClient({ command: "slow", args: [], initTimeoutS: 1 }, () => silent);
        await expect(client.start()).rejects.toThrow("mcp: initialize timed out after 1s");
        await client.close();
    });
});
