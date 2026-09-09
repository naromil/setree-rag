import type { EngineConfig } from "../chat/config.ts";

// Shared MCP wire types for the merged server: protocol framing types plus the
// engine-facing ToolResult. readLines is the one byte-stream helper shared by
// serveStdio (src/mcp/protocol.ts) — it came from the deleted spawned-client
// transport (ADR-0026) and its body is unchanged from there.

export interface McpToolDescriptor {
    name: string;
    description: string;
    inputSchema: unknown;
}

export interface McpCallResult {
    content: string;
    isError: boolean;
}

// The single success payload of one tool call (MCP tool result): plain text
// content plus the isError flag. `isError` marks a HANDLER-level failure (a
// semantic rejection like an empty prompt) — the call still returns a
// well-formed result, exactly like the MCP protocol prescribes.
export type ToolResult = { text: string; isError: boolean };

// The chat session's client face — the structural seam ChatSessionDeps.client
// is widened to (agent.ts): EngineClient implements it; tests inject fakes.
// updateEngineConfig is the engine-config channel used by reconfigure (a
// no-op for non-engine clients).
export interface ChatClient {
    start(): Promise<void>;
    readonly connected: boolean;
    listTools(): Promise<McpToolDescriptor[]>;
    callTool(name: string, args: unknown): Promise<McpCallResult>;
    updateEngineConfig(cfg: EngineConfig | undefined): void;
    close(): Promise<void>;
}

// Splits a byte stream into lines: accumulates chunks, splits on "\n",
// strips a trailing "\r", skips empty lines, and flushes a final partial
// line (one without its newline) at EOF.
export async function* readLines(stream: AsyncIterable<Uint8Array>): AsyncIterable<string> {
    let pending = "";
    const decoder = new TextDecoder();
    for await (const chunk of stream) {
        pending += decoder.decode(chunk, { stream: true });
        for (;;) {
            const nl = pending.indexOf("\n");
            if (nl < 0) break;
            let line = pending.slice(0, nl);
            pending = pending.slice(nl + 1);
            if (line.endsWith("\r")) line = line.slice(0, -1);
            if (line !== "") yield line;
        }
    }
    pending += decoder.decode(); // flush any held-back multi-byte sequence
    if (pending.endsWith("\r")) pending = pending.slice(0, -1);
    if (pending !== "") yield pending;
}
