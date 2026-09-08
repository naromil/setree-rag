// Stdio JSON-RPC 2.0 client for the C++ setr-mcp-server: newline-delimited,
// one request line -> one response line. Owns the child process lifecycle
// (spawn -> initialize handshake -> notifications/initialized -> lazy
// tools/list), per-request id matching, and bounded stderr capture.
// One stdout pump total: readLines() feeds every request, so EOF detection
// needs no second iterator over the same ReadableStream.

import type { ChatMcpConfig } from "./config.ts";

export interface McpToolDescriptor {
    name: string;
    description: string;
    inputSchema: unknown;
}

export interface McpCallResult {
    content: string;
    isError: boolean;
}

// The process-handle shape actually used; Bun.spawn returns this shape.
export interface McpProcess {
    stdin: { write(line: string): void; end(): void };
    stdout: AsyncIterable<Uint8Array>;
    stderr: AsyncIterable<Uint8Array>;
    kill(): void;
    exited: Promise<number>;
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

interface JsonRpcError {
    code: number;
    message: string;
}

const kCallTimeoutMs = 30_000;

export class McpClient {
    private readonly cfg: ChatMcpConfig;
    private readonly spawnOverride?: (cfg: ChatMcpConfig) => McpProcess;
    private proc: McpProcess | null = null;
    private startPromise: Promise<void> | null = null;
    private lines: AsyncIterable<string> | null = null;
    private nextId = 1;
    private toolCache: McpToolDescriptor[] | null = null;
    private closed = false;
    // Bounded ring for future debugging; never printed.
    private stderrTail = "";
    private stderrPump: Promise<void> | null = null;

    constructor(cfg: ChatMcpConfig, spawnOverride?: (cfg: ChatMcpConfig) => McpProcess) {
        this.cfg = cfg;
        this.spawnOverride = spawnOverride;
    }

    get connected(): boolean {
        return this.proc !== null;
    }

    start(): Promise<void> {
        if (this.startPromise === null) {
            const started = this.doStart();
            // A failed handshake must not wedge the client: drop the cached
            // promise so a later start() can retry from scratch.
            const wrapped = started.catch((err: unknown) => {
                if (this.startPromise === wrapped) this.startPromise = null;
                throw err;
            });
            this.startPromise = wrapped;
        }
        return this.startPromise;
    }

    private async doStart(): Promise<void> {
        let proc: McpProcess;
        try {
            if (this.spawnOverride !== undefined) {
                proc = this.spawnOverride(this.cfg);
            } else {
                proc = Bun.spawn({
                    cmd: [this.cfg.command, ...this.cfg.args],
                    stdin: "pipe",
                    stdout: "pipe",
                    stderr: "pipe",
                }) as unknown as McpProcess;
            }
        } catch (err) {
            throw new Error(`mcp: cannot spawn ${this.cfg.command}: ${(err as Error).message}`, {
                cause: err,
            });
        }
        this.proc = proc;
        this.lines = readLines(proc.stdout);
        this.pumpStderr(proc);
        try {
            await this.withTimeout(
                this.initialize(proc),
                this.cfg.initTimeoutS * 1000,
                () => `mcp: initialize timed out after ${this.cfg.initTimeoutS}s`,
            );
        } catch (err) {
            // Handshake failed: tear the process down so `connected` is honest
            // and a retried start() begins from a clean state.
            if (this.proc === proc) {
                this.proc = null;
                this.lines = null;
                proc.kill();
            }
            throw err;
        }
        // Notification only: no id, no response expected.
        this.send(proc, { jsonrpc: "2.0", method: "notifications/initialized" });
    }

    private pumpStderr(proc: McpProcess): void {
        this.stderrPump = (async () => {
            try {
                for await (const chunk of proc.stderr) {
                    this.stderrTail = (this.stderrTail + new TextDecoder().decode(chunk)).slice(
                        -2000,
                    );
                }
            } catch {
                // Stream torn down on close/kill: nothing to capture.
            }
        })();
    }

    private send(proc: McpProcess, body: object): void {
        if (this.closed) return;
        // Bun's FileSink flushes automatically; one JSON line per write.
        proc.stdin.write(JSON.stringify(body) + "\n");
    }

    private sendRequest(proc: McpProcess, method: string, params: object): number {
        const id = this.nextId++;
        this.send(proc, { jsonrpc: "2.0", id, method, params });
        return id;
    }

    async close(): Promise<void> {
        this.closed = true;
        this.startPromise = null;
        this.lines = null;
        this.toolCache = null;
        const pump = this.stderrPump;
        this.stderrPump = null;
        const proc = this.proc;
        this.proc = null;
        if (proc !== null) proc.kill();
        if (proc !== null) {
            // Drain the exit (kill resolves `exited` for real processes); the
            // 1s cap covers fakes whose `exited` never settles. The stderr
            // pump is background-only and never settles for such fakes, so it
            // must never be awaited past the cap.
            await Promise.race([
                proc.exited.catch(() => undefined),
                pump ?? Promise.resolve(),
                new Promise<void>((resolve) => setTimeout(resolve, 1000)),
            ]);
        }
    }

    // Iterates the shared stdout pump until the response for `id` arrives.
    // Uses the raw iterator protocol on purpose: an early return out of a
    // `for await` would call iterator.return() and permanently close the ONE
    // generator every request shares. Anything else (notifications, other
    // ids, non-JSON lines) is skipped.
    private async nextResponse(
        proc: McpProcess,
        id: number,
        deathDetail: (code: number) => string,
    ): Promise<Record<string, unknown>> {
        if (this.lines === null) throw new Error("mcp: server exited unexpectedly");
        const iterator = this.lines[Symbol.asyncIterator]();
        for (;;) {
            const { value, done } = await iterator.next();
            if (done === true) break;
            let parsed: Record<string, unknown>;
            try {
                parsed = JSON.parse(value) as Record<string, unknown>;
            } catch {
                continue; // Not JSON: skip and keep scanning for the response.
            }
            if (parsed["jsonrpc"] !== "2.0" || parsed["id"] !== id) continue;
            return parsed;
        }
        // EOF: wait out the exit so the reported code is real.
        const code = await proc.exited.catch(() => -1);
        throw new Error(deathDetail(code));
    }

    // Races `op` against the timeout; server death surfaces through `op`
    // rejecting (nextResponse throws on EOF, with the caller's detail).
    private withTimeout<T>(op: Promise<T>, ms: number, message: () => string): Promise<T> {
        const { promise: timeout, reject } = Promise.withResolvers<never>();
        const timer: Timer = setTimeout(() => reject(new Error(message())), ms);
        return Promise.race([op, timeout]).finally(() => {
            clearTimeout(timer);
        });
    }

    private async initialize(proc: McpProcess): Promise<void> {
        const id = this.sendRequest(proc, "initialize", {
            protocolVersion: "2025-06-18",
            capabilities: {},
            clientInfo: { name: "setr-inspect-chat", version: "0.1.0" },
        });
        const response = await this.nextResponse(proc, id, (code) => {
            return `mcp: server exited unexpectedly (code ${code})`;
        });
        if (response["error"] !== undefined) {
            const err = response["error"] as JsonRpcError;
            throw new Error(`mcp: initialize failed: ${err.message}`);
        }
    }

    private async ensureReady(): Promise<void> {
        await this.start();
        await this.ensureTools();
    }

    private async ensureTools(): Promise<void> {
        if (this.toolCache !== null) return;
        const proc = this.proc;
        if (proc === null) throw new Error("mcp: server exited unexpectedly");
        const id = this.sendRequest(proc, "tools/list", {});
        const response = await this.withTimeout(
            this.nextResponse(proc, id, () => {
                return "mcp: server exited unexpectedly";
            }),
            kCallTimeoutMs,
            () => "mcp: tools/list timed out",
        );
        if (response["error"] !== undefined) {
            const err = response["error"] as JsonRpcError;
            throw new Error(`mcp: tools/list failed: ${err.message}`);
        }
        const result = response["result"] as { tools?: unknown } | undefined;
        const tools = Array.isArray(result?.["tools"]) ? result["tools"] : [];
        this.toolCache = tools.map((entry) => {
            const tool = entry as Record<string, unknown>;
            return {
                name: tool["name"] as string,
                description: tool["description"] as string,
                inputSchema: tool["inputSchema"],
            };
        });
    }

    async listTools(): Promise<McpToolDescriptor[]> {
        await this.ensureReady();
        return this.toolCache ?? [];
    }

    async callTool(name: string, args: unknown): Promise<McpCallResult> {
        await this.ensureReady();
        const proc = this.proc;
        if (proc === null) throw new Error("mcp: server exited unexpectedly");
        const id = this.sendRequest(proc, "tools/call", { name, arguments: args });
        const response = await this.withTimeout(
            this.nextResponse(proc, id, () => "mcp: server exited unexpectedly"),
            kCallTimeoutMs,
            () => `mcp: tool ${name} timed out`,
        );
        if (response["error"] !== undefined) {
            const err = response["error"] as JsonRpcError;
            const detail =
                typeof err.message === "string" && err.message !== ""
                    ? err.message
                    : "unknown error";
            throw new Error(`mcp: tool call failed: ${detail}`);
        }
        const result = (response["result"] ?? {}) as Record<string, unknown>;
        const content = Array.isArray(result["content"]) ? result["content"] : [];
        const first = content[0] as Record<string, unknown> | undefined;
        return {
            content: typeof first?.["text"] === "string" ? (first["text"] as string) : "",
            isError: result["isError"] === true,
        };
    }
}
