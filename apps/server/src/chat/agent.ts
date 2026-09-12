// Chat agent: OpenAI-compatible chat-completions call, fenced tool_call
// protocol, and the multi-round ChatSession loop over the in-process engine
// client (ChatClient seam — EngineClient in production).
// Wire note: unlike the C++ OpenAiCompatibleLlm (which never sends max_tokens;
// ADR-0011 binds that contract to the maintenance wire only), the chat always
// sends temperature and max_tokens.

import {
    kDefaultChatConfigPath,
    kEngineFieldFileKeys,
    kMaskedApiKey,
    loadChatConfig,
    maskChatConfig,
    parseChatConfigBody,
    serializeChatConfig,
    type ChatConfig,
    type ChatLlmConfig,
    type EngineConfig,
} from "./config.ts";
import type { ChatClient, McpCallResult, McpToolDescriptor } from "../mcp/types.ts";
import { EngineClient } from "../engine/client.ts";
import type { EngineCliOptions } from "../engine/config.ts";
import { fitHistoryToWindow } from "./guardrails.ts";
import type { ChatMessage } from "./guardrails.ts";
import { writeFileSync } from "node:fs";

export type { ChatMessage } from "./guardrails.ts";

export interface ChatTurnEvent {
    kind:
        | "assistant"
        | "tool_call"
        | "tool_result"
        | "manual_tool_result"
        | "system"
        | "error"
        | "user";
    text: string;
}

// Hard cap on model->tool round trips per user turn; exceeded -> system event.
export const kMaxToolRounds = 8;

// A second concurrent turn on one session is rejected with this error event
// (the session's history and abort handle are single-turn state).
export const kTurnInFlightMessage = "a turn is already running";

export async function completeChat(
    llm: ChatLlmConfig,
    messages: ChatMessage[],
    signal?: AbortSignal,
): Promise<string> {
    const combined = signal
        ? AbortSignal.any([signal, AbortSignal.timeout(llm.timeoutS * 1000)])
        : AbortSignal.timeout(llm.timeoutS * 1000);
    const body: Record<string, unknown> = {
        messages,
        temperature: llm.temperature,
        max_tokens: llm.maxTokens,
        ...(llm.model !== undefined ? { model: llm.model } : {}),
    };
    const headers: Record<string, string> = { "content-type": "application/json" };
    if (llm.apiKey !== undefined) headers["authorization"] = `Bearer ${llm.apiKey}`;
    let response: Response;
    try {
        response = await fetch(`${llm.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
            method: "POST",
            headers,
            body: JSON.stringify(body),
            signal: combined,
        });
    } catch (err) {
        throw new Error(`llm: request failed: ${(err as Error).message}`, { cause: err });
    }
    const text = await response.text();
    if (!response.ok) {
        throw new Error(`llm: HTTP ${response.status}: ${text.slice(0, 200)}`);
    }
    let parsed: { choices?: Array<{ message?: { content?: unknown } }> };
    try {
        parsed = JSON.parse(text) as typeof parsed;
    } catch {
        throw new Error("llm: response has no choices");
    }
    const content = parsed["choices"]?.[0]?.["message"]?.["content"];
    if (typeof content !== "string") throw new Error("llm: response has no choices");
    return content; // reasoning_content is ignored.
}

export function extractToolCall(text: string): { name: string; arguments: unknown } | null {
    const regex = /```tool_call\n([\s\S]*?)\n```/g;
    let match: RegExpExecArray | null;
    let last: RegExpExecArray | null = null;
    while ((match = regex.exec(text)) !== null) last = match;
    if (last === null) return null;
    let parsed: Record<string, unknown>;
    try {
        parsed = JSON.parse(last[1]) as Record<string, unknown>;
    } catch {
        return null;
    }
    const name = parsed["name"];
    const args = parsed["arguments"];
    if (
        typeof name !== "string" ||
        typeof args !== "object" ||
        args === null ||
        Array.isArray(args)
    ) {
        return null;
    }
    return { name, arguments: args };
}

const kSystemPromptHead = `You are the assistant inside the SETree inspect tool, a diagnostics console for
a SETree knowledge tree. You can call the SETree MCP tools listed below to
inspect and manipulate that tree.

To call a tool, end your reply with exactly one block:
\`\`\`tool_call
{"name": "<tool>", "arguments": {...}}
\`\`\`

The result will be returned to you as a follow-up message. Call at most one
tool per reply. When you have enough information, reply to the user directly
with no tool_call block.

Tools:`;

export function buildSystemPrompt(tools: McpToolDescriptor[], extra?: string): string {
    const lines = tools.map((tool) => {
        return `- ${tool.name}: ${tool.description}\n  ${JSON.stringify(tool.inputSchema)}`;
    });
    let prompt = `${kSystemPromptHead}${tools.length > 0 ? `\n${lines.join("\n")}` : ""}`;
    if (extra !== undefined && extra.trim() !== "") prompt += `\n\n${extra}`;
    return prompt;
}

interface ChatSessionDeps {
    complete?: typeof completeChat;
    // The in-process client (EngineClient in production; fakes in tests).
    client: ChatClient;
}

export class ChatSession {
    private llm: ChatLlmConfig;
    private readonly deps: ChatSessionDeps;
    private client: ChatClient | null = null;
    private startPromise: Promise<void> | null = null;
    private toolCache: McpToolDescriptor[] | null = null;
    private history: ChatMessage[] = [];
    private transcriptEvents: ChatTurnEvent[] = [];
    private turnController: AbortController | null = null;
    private abortRequested = false;
    private reconfigureRequested = false;
    private turnInFlight = false;

    // The engine config is NOT session state: it rides on the injected client
    // (EngineClient.updateEngineConfig), which is the only consumer.
    constructor(llm: ChatLlmConfig, deps: ChatSessionDeps) {
        this.llm = llm;
        if (deps.client === undefined) {
            throw new Error("mcp: chat session requires an engine client (internal wiring error)");
        }
        this.deps = deps;
    }

    status(): { connected: boolean; tools: McpToolDescriptor[] } {
        return { connected: this.client?.connected ?? false, tools: this.toolCache ?? [] };
    }

    private push(
        events: ChatTurnEvent[],
        event: ChatTurnEvent,
        onEvent?: (e: ChatTurnEvent) => void,
    ): void {
        this.transcriptEvents.push(event);
        events.push(event);
        onEvent?.(event);
    }

    // Starts the in-process client once; concurrent callers share the
    // in-flight start. On first success the tool list is cached (registry
    // descriptors — no engine create yet). A FAILED start must not wedge the
    // session (the engine lib can be missing mid-build and appear later):
    // the cached promise is dropped so the next caller retries, mirroring
    // EngineClient.start's single-flight guard.
    private async ensureStarted(): Promise<void> {
        if (this.client === null) {
            this.client = this.deps.client;
        }
        if (this.startPromise === null) {
            const started = this.client.start().then(async () => {
                this.toolCache = (await this.client?.listTools()) ?? [];
            });
            const wrapped = started.catch((err: unknown) => {
                if (this.startPromise === wrapped) {
                    this.startPromise = null;
                    this.client = null;
                    this.toolCache = null;
                }
                throw err;
            });
            this.startPromise = wrapped;
        }
        await this.startPromise;
    }

    private ensureSystemMessage(): void {
        if (this.history[0]?.role !== "system") {
            this.history.unshift({
                role: "system",
                content: buildSystemPrompt(this.toolCache ?? [], this.llm.systemPrompt),
            });
        }
    }

    async turn(userText: string, onEvent?: (e: ChatTurnEvent) => void): Promise<ChatTurnEvent[]> {
        const events: ChatTurnEvent[] = [];
        if (this.turnInFlight) {
            // Two overlapping turns would interleave into one history and
            // overwrite the abort handle; answer as an error event instead.
            const busy: ChatTurnEvent = { kind: "error", text: kTurnInFlightMessage };
            this.transcriptEvents.push(busy);
            events.push(busy);
            onEvent?.(busy);
            return events;
        }
        this.turnInFlight = true;
        try {
            try {
                await this.ensureStarted();
            } catch (err) {
                this.push(events, { kind: "error", text: (err as Error).message }, onEvent);
                return events;
            }
            this.ensureSystemMessage();
            this.history.push({ role: "user", content: userText });
            this.transcriptEvents.push({ kind: "user", text: userText });
            const controller = new AbortController();
            this.turnController = controller;
            const complete = this.deps.complete ?? completeChat;
            try {
                for (let round = 0; round < kMaxToolRounds; ++round) {
                    const sent = fitHistoryToWindow(this.history, this.llm.contextWindow);
                    let raw: string;
                    try {
                        raw = await complete(this.llm, sent, controller.signal);
                    } catch (err) {
                        const message = (err as Error).message;
                        const text = this.reconfigureRequested
                            ? "chat reconfigured"
                            : this.abortRequested
                              ? "aborted"
                              : message;
                        this.reconfigureRequested = false;
                        this.abortRequested = false;
                        this.push(events, { kind: "error", text }, onEvent);
                        return events;
                    }
                    this.history.push({ role: "assistant", content: raw });
                    const call = extractToolCall(raw);
                    if (call === null) {
                        this.push(events, { kind: "assistant", text: raw }, onEvent);
                        return events;
                    }
                    this.push(
                        events,
                        {
                            kind: "tool_call",
                            text: `-> tool ${call.name} ${JSON.stringify(call.arguments ?? {})}`,
                        },
                        onEvent,
                    );
                    let res: McpCallResult;
                    try {
                        // ensureStarted() above guarantees a live client (the
                        // constructor requires deps.client); a mid-turn reconfigure
                        // aborts at the pending complete() await instead of here.
                        // callTool always resolves or throws — no "server exited"
                        // case exists in the in-process design.
                        res = await this.client!.callTool(call.name, call.arguments ?? {});
                    } catch (err) {
                        this.push(events, { kind: "error", text: (err as Error).message }, onEvent);
                        return events;
                    }
                    const resultText = `(tool result ${call.name} isError=${res.isError})\n${res.content}`;
                    this.push(events, { kind: "tool_result", text: resultText }, onEvent);
                    this.history.push({ role: "user", content: resultText });
                }
                // Every round produced a tool call: stop the turn with a system note.
                this.push(
                    events,
                    { kind: "system", text: "tool round limit (8) reached; stopping this turn" },
                    onEvent,
                );
                return events;
            } finally {
                if (this.turnController === controller) this.turnController = null;
            }
        } finally {
            this.turnInFlight = false;
        }
    }

    async manualTool(name: string, args: unknown): Promise<ChatTurnEvent> {
        try {
            await this.ensureStarted();
        } catch (err) {
            const event = { kind: "error" as const, text: (err as Error).message };
            this.transcriptEvents.push(event);
            return event;
        }
        this.ensureSystemMessage();
        const tool = this.toolCache?.find((candidate) => candidate.name === name);
        if (tool === undefined) {
            const event = { kind: "error" as const, text: `unknown tool ${name}` };
            this.transcriptEvents.push(event);
            return event;
        }
        let res: McpCallResult;
        try {
            // ensureStarted() above guarantees a live client; callTool always
            // resolves or throws (no "server exited" case in-process).
            res = await this.client!.callTool(name, args);
        } catch (err) {
            const event = { kind: "error" as const, text: (err as Error).message };
            this.transcriptEvents.push(event);
            return event;
        }
        const event = {
            kind: "manual_tool_result" as const,
            text: `(manual tool run ${name} isError=${res.isError})\n${res.content}`,
        };
        this.transcriptEvents.push(event);
        // Manual runs ARE agent-visible history (locked design decision).
        this.history.push({ role: "user", content: `[manual tool run ${name}]\n${res.content}` });
        return event;
    }

    reset(): void {
        this.transcriptEvents = [];
        this.history = [];
    }

    transcript(): ChatTurnEvent[] {
        return [...this.transcriptEvents];
    }

    /** Ensure-started tool descriptors (drives the CLI /tools command). */
    async tools(): Promise<McpToolDescriptor[]> {
        await this.ensureStarted();
        return this.toolCache ?? [];
    }

    abort(): void {
        if (this.turnController !== null) {
            this.abortRequested = true;
            this.turnController.abort();
        }
    }

    async close(): Promise<void> {
        await this.client?.close();
        this.client = null;
        this.startPromise = null;
    }

    reconfigure(next: ChatConfig): void {
        this.llm = next.llm;
        // The injected client keeps the engine config current, then is always
        // closed (parity with the old close-and-respawn-on-save: the engine is
        // destroyed and rebuilt on next use).
        const client = this.client ?? this.deps.client;
        client.updateEngineConfig(next.mcp);
        if (this.turnController !== null) {
            this.reconfigureRequested = true;
            this.turnController.abort();
        }
        void client.close();
        this.client = null;
        this.startPromise = null;
        this.toolCache = null;
    }
}

export interface ChatHostDeps {
    status(): {
        enabled: boolean;
        configured: boolean;
        connected: boolean;
        tools: McpToolDescriptor[];
    };
    /** Ensure-started tool descriptors (lets /api/chat/status list tools on a fresh session). */
    tools(): Promise<McpToolDescriptor[]>;
    transcript(): ChatTurnEvent[];
    turn(text: string): Promise<ChatTurnEvent[]>;
    reset(): void;
    stop(): void;
    manualTool(name: string, args: unknown): Promise<ChatTurnEvent>;
    config(): { configured: true; cfg: ChatConfig } | { configured: false };
    saveConfig(masked: ChatConfig): Promise<{ ok: true } | { ok: false; error: string }>;
    close(): Promise<void>;
}

// The web UI POSTs camelCase {llm, mcp}; the file format is snake_case
// {chat, mcp}, so this maps the wire namespace to the file namespace.
// Value errors reuse file-namespace messages from parseChatConfigBody.
function wireToFileBody(masked: unknown): Record<string, unknown> {
    if (typeof masked !== "object" || masked === null || Array.isArray(masked)) {
        throw new Error("top level must be a JSON object");
    }
    const wire = masked as Record<string, unknown>;
    for (const key of Object.keys(wire)) {
        if (key !== "llm" && key !== "mcp") throw new Error(`unknown key "${key}"`);
    }
    const llmWire = wire["llm"];
    if (typeof llmWire !== "object" || llmWire === null || Array.isArray(llmWire)) {
        throw new Error('"llm" must be a JSON object');
    }
    const mcpWire = wire["mcp"];
    if (typeof mcpWire !== "object" || mcpWire === null || Array.isArray(mcpWire)) {
        throw new Error('"mcp" must be a JSON object');
    }
    const kLlmKeys: Record<string, string> = {
        baseUrl: "base_url",
        model: "model",
        apiKey: "api_key",
        temperature: "temperature",
        maxTokens: "max_tokens",
        contextWindow: "context_window",
        timeoutS: "timeout_s",
        systemPrompt: "system_prompt",
    };
    const chat: Record<string, unknown> = {};
    for (const [wireKey, value] of Object.entries(llmWire as Record<string, unknown>)) {
        const fileKey = kLlmKeys[wireKey];
        if (fileKey === undefined) throw new Error(`unknown key "llm.${wireKey}"`);
        chat[fileKey] = value;
    }
    // The wire mcp object's camel keys are the EngineConfig fields; the
    // canonical camel -> file-key map lives in config.ts. The wire is
    // untrusted, so the lookup is cast and validated at runtime below: an
    // unknown key yields undefined here and throws — never a silent pass.
    const mcp: Record<string, unknown> = {};
    for (const [wireKey, value] of Object.entries(mcpWire as Record<string, unknown>)) {
        const fileKey = kEngineFieldFileKeys[wireKey as keyof EngineConfig];
        if (fileKey === undefined) throw new Error(`unknown key "mcp.${wireKey}"`);
        mcp[fileKey] = value;
    }
    return { chat, mcp };
}

function validateAndWriteConfig(
    masked: ChatConfig,
    existingKey: string | undefined,
    configPath: string,
): { ok: true; cfg: ChatConfig } | { ok: false; error: string } {
    let parsed: ChatConfig;
    try {
        const fileBody = wireToFileBody(masked);
        const chat = fileBody["chat"] as Record<string, unknown>;
        const key = chat["api_key"];
        if (key === undefined || key === "" || key === kMaskedApiKey) {
            if (existingKey !== undefined) chat["api_key"] = existingKey;
            else delete chat["api_key"];
        }
        parsed = parseChatConfigBody(fileBody);
    } catch (err) {
        return { ok: false, error: (err as Error).message };
    }
    writeFileSync(configPath, serializeChatConfig(parsed), { mode: 0o600 });
    return { ok: true, cfg: parsed };
}

// configPath is the RESOLVED chat config file (--chat / SETR_SERVER_CONFIG /
// the default path) — the file every save writes, so a session started from a
// custom path keeps editing that file instead of the default one.
export function createChatHost(
    cfg: ChatConfig,
    engineCli: EngineCliOptions,
    configPath: string = kDefaultChatConfigPath,
): ChatHostDeps {
    let current = cfg;
    // ONE EngineClient per host: the session holds it across reconfigure
    // cycles (close destroys the engine; the client object survives).
    const client = new EngineClient(engineCli);
    client.updateEngineConfig(cfg.mcp);
    const session = new ChatSession(cfg.llm, { client });
    return {
        status: () => ({ enabled: true, configured: true, ...session.status() }),
        tools: () => session.tools(),
        transcript: () => session.transcript(),
        turn: (text: string) => session.turn(text),
        reset: () => session.reset(),
        stop: () => session.abort(),
        manualTool: (name: string, args: unknown) => session.manualTool(name, args),
        config: () => ({ configured: true as const, cfg: maskChatConfig(current) }),
        saveConfig: async (masked: ChatConfig) => {
            const r = validateAndWriteConfig(masked, current.llm.apiKey, configPath);
            if (!r.ok) return r;
            current = r.cfg;
            session.reconfigure(r.cfg);
            return { ok: true as const };
        },
        close: () => session.close(),
    };
}

export function createUnconfiguredChatHost(
    engineCli: EngineCliOptions,
    configPath: string = kDefaultChatConfigPath,
): ChatHostDeps {
    const notConfigured = "chat is not configured — open Settings";
    let inner: ChatHostDeps | null = null;
    return {
        status: () =>
            inner?.status() ?? { enabled: false, configured: false, connected: false, tools: [] },
        tools: () => inner?.tools() ?? Promise.resolve([]),
        transcript: () => inner?.transcript() ?? [],
        turn: (text: string) =>
            inner?.turn(text) ?? Promise.resolve([{ kind: "error" as const, text: notConfigured }]),
        reset: () => inner?.reset(),
        stop: () => inner?.stop(),
        manualTool: (name: string, args: unknown) =>
            inner?.manualTool(name, args) ??
            Promise.resolve({ kind: "error" as const, text: notConfigured }),
        config: () => inner?.config() ?? { configured: false as const },
        saveConfig: async (masked: ChatConfig) => {
            const r = validateAndWriteConfig(masked, undefined, configPath);
            if (!r.ok) return r;
            inner = createChatHost(loadChatConfig(configPath), engineCli, configPath);
            return { ok: true as const };
        },
        close: () => inner?.close() ?? Promise.resolve(),
    };
}
