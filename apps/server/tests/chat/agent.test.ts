// agent tests: ChatSession turn loop with injected fake complete + fake
// client, completeChat wire behavior against a local Bun.serve mock, and the
// fenced tool_call protocol. Error strings are contract; all cross-task
// waiting is promise-gated (no wall-clock timers).

import { afterAll, describe, expect, test } from "bun:test";

import {
    completeChat,
    extractToolCall,
    buildSystemPrompt,
    ChatSession,
    kMaxToolRounds,
    kTurnInFlightMessage,
} from "../../src/chat/agent.ts";
import type { ChatLlmConfig, EngineConfig } from "../../src/chat/config.ts";
import type { ChatMessage } from "../../src/chat/guardrails.ts";
import type { ChatClient, McpCallResult, McpToolDescriptor } from "../../src/mcp/types.ts";

function kLlm(overrides: Partial<ChatLlmConfig> = {}): ChatLlmConfig {
    return {
        baseUrl: "http://localhost:9/v1",
        temperature: 0,
        maxTokens: 2048,
        contextWindow: 32768,
        timeoutS: 600,
        ...overrides,
    };
}

function kMcp(): EngineConfig {
    return {};
}

// A model reply carrying one fenced tool_call block.
function toolCallReply(name: string, args: unknown): string {
    return `Checking.\n\`\`\`tool_call\n${JSON.stringify({ name, arguments: args })}\n\`\`\``;
}

// Records every complete() call and replays a FIFO of replies.
function makeFakeComplete(responses: string[]): {
    complete: (llm: ChatLlmConfig, messages: ChatMessage[]) => Promise<string>;
    calls: Array<{ llm: ChatLlmConfig; messages: ChatMessage[] }>;
} {
    const calls: Array<{ llm: ChatLlmConfig; messages: ChatMessage[] }> = [];
    return {
        calls,
        complete: async (llm, messages) => {
            calls.push({ llm, messages: messages.map((m) => ({ ...m })) });
            const next = responses.shift();
            if (next === undefined) throw new Error("fake complete exhausted");
            return next;
        },
    };
}

// Fake ChatClient seam: records start/close/callTool and replays scripted
// results or rejections (structurally the ChatClient interface — no cast
// needed).
class FakeClient implements ChatClient {
    started = 0;
    closed = 0;
    engineUpdates = 0;
    calls: Array<{ name: string; args: unknown }> = [];
    private outcomes: Array<McpCallResult | Error> = [];

    constructor(...outcomes: Array<McpCallResult | Error>) {
        this.outcomes = outcomes;
    }

    start(): Promise<void> {
        this.started += 1;
        return Promise.resolve();
    }

    get connected(): boolean {
        return this.started > 0 && this.closed === 0;
    }

    listTools(): Promise<McpToolDescriptor[]> {
        return Promise.resolve([
            { name: "stats", description: "Tree statistics.", inputSchema: {} },
        ]);
    }

    callTool(name: string, args: unknown): Promise<McpCallResult> {
        this.calls.push({ name, args });
        const next = this.outcomes.shift();
        if (next === undefined) return Promise.resolve({ content: "unused", isError: false });
        return next instanceof Error ? Promise.reject(next) : Promise.resolve(next);
    }

    updateEngineConfig(): void {
        this.engineUpdates += 1;
    }

    close(): Promise<void> {
        this.closed += 1;
        return Promise.resolve();
    }
}

// A client that fails to start `failures` times and then behaves normally:
// the engine library can be missing on the first attempt and appear later.
class FlakyStartClient extends FakeClient {
    startCount = 0;

    constructor(private readonly failures: number) {
        super();
    }

    override start(): Promise<void> {
        this.startCount += 1;
        if (this.startCount <= this.failures) {
            return Promise.reject(new Error(kStartFailure));
        }
        return super.start();
    }
}

const kStartFailure = "mcp: cannot load engine library (tried: /missing.so): no such file";

function injected(
    complete: (
        llm: ChatLlmConfig,
        messages: ChatMessage[],
        signal?: AbortSignal,
    ) => Promise<string>,
    client: FakeClient,
): { complete: typeof completeChat; client: ChatClient } {
    return { complete, client };
}

describe("extractToolCall", () => {
    test("returns null on plain text", () => {
        expect(extractToolCall("just an answer")).toBeNull();
    });

    test("parses the LAST fenced block; rejects malformed interiors", () => {
        const two = [
            "```tool_call",
            '{"name": "a", "arguments": {"x": 1}}',
            "```",
            "```tool_call",
            '{"name": "b", "arguments": {}}',
            "```",
        ].join("\n");
        expect(extractToolCall(two)).toEqual({ name: "b", arguments: {} });
        expect(extractToolCall("```tool_call\n{nope\n```")).toBeNull();
        expect(extractToolCall('```tool_call\n{"name": "a", "arguments": [1]}\n```')).toBeNull();
        expect(extractToolCall('```tool_call\n{"name": 7, "arguments": {}}\n```')).toBeNull();
    });
});

describe("buildSystemPrompt", () => {
    test("exact template: head, tools block, and optional extra", () => {
        const tools: McpToolDescriptor[] = [
            { name: "stats", description: "Tree statistics.", inputSchema: { type: "object" } },
        ];
        const prompt = buildSystemPrompt(tools, "be terse");
        expect(prompt.startsWith("You are the assistant inside the SETree inspect tool")).toBe(
            true,
        );
        expect(prompt).toContain(
            "```tool_call\n" + '{"name": "<tool>", "arguments": {...}}' + "\n```",
        );
        expect(prompt).toContain("- stats: Tree statistics.\n  {" + '"type":"object"}');
        expect(prompt.endsWith("\n\nbe terse")).toBe(true);
        // Without extra there is no trailing blank line.
        expect(buildSystemPrompt([], undefined).endsWith("Tools:")).toBe(true);
        // Blank/whitespace extra is treated as absent.
        expect(buildSystemPrompt([], "  ")).not.toContain("\n\n  ");
    });
});

describe("ChatSession.turn with fake deps", () => {
    test("plain answer: single assistant event; client started, no tool calls", async () => {
        const fake = makeFakeComplete(["42"]);
        const client = new FakeClient();
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        const events = await session.turn("hi");
        expect(events).toEqual([{ kind: "assistant", text: "42" }]);
        expect(client.started).toBe(1);
        expect(client.calls).toEqual([]);
    });

    test("turn records the user text in the transcript only", async () => {
        const fake = makeFakeComplete(["42"]);
        const client = new FakeClient();
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        const events = await session.turn("hi");
        expect(session.transcript()[0]).toEqual({ kind: "user", text: "hi" });
        expect(events.some((e) => e.kind === "user")).toBe(false);
        session.reset();
        expect(session.transcript()).toEqual([]);
    });

    test("one tool round: tool_call -> tool_result -> assistant; result re-enters history", async () => {
        const fake = makeFakeComplete([toolCallReply("stats", {}), "5 nodes total"]);
        const client = new FakeClient({ content: "stats: nodes=5", isError: false });
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        const events = await session.turn("count nodes");
        expect(events.map((e) => e.kind)).toEqual(["tool_call", "tool_result", "assistant"]);
        expect(events[0]).toEqual({ kind: "tool_call", text: "-> tool stats {}" });
        expect(events[1]).toEqual({
            kind: "tool_result",
            text: "(tool result stats isError=false)\nstats: nodes=5",
        });
        expect(events[2]).toEqual({ kind: "assistant", text: "5 nodes total" });
        expect(fake.calls[1].messages.at(-1)).toEqual({
            role: "user",
            content: "(tool result stats isError=false)\nstats: nodes=5",
        });
        expect(client.calls).toEqual([{ name: "stats", args: {} }]);
    });

    test("two tool rounds then answer", async () => {
        const fake = makeFakeComplete([
            toolCallReply("stats", {}),
            toolCallReply("stats", { deep: true }),
            "done",
        ]);
        const client = new FakeClient(
            { content: "r1", isError: false },
            { content: "r2", isError: true },
        );
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        const events = await session.turn("go");
        expect(events.map((e) => e.kind)).toEqual([
            "tool_call",
            "tool_result",
            "tool_call",
            "tool_result",
            "assistant",
        ]);
        expect(events[3]).toEqual({
            kind: "tool_result",
            text: "(tool result stats isError=true)\nr2",
        });
        expect(client.calls.length).toBe(2);
    });

    test("parse-failure reply falls through as the assistant text", async () => {
        const raw = "```tool_call\n{broken\n```";
        const fake = makeFakeComplete([raw]);
        const client = new FakeClient();
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        const events = await session.turn("hi");
        expect(events).toEqual([{ kind: "assistant", text: raw }]);
        expect(client.calls).toEqual([]);
    });

    test("tool-call on an unknown tool surfaces the client error text", async () => {
        const fake = makeFakeComplete([toolCallReply("nope", {})]);
        const client = new FakeClient(new Error("unknown tool nope"));
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        const events = await session.turn("hi");
        expect(events[1]).toEqual({ kind: "error", text: "unknown tool nope" });
    });

    test("round cap: eight tool rounds end with the system limit event", async () => {
        const fake = makeFakeComplete(Array.from({ length: 9 }, () => toolCallReply("stats", {})));
        const client = new FakeClient();
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        const events = await session.turn("hi");
        expect(events.at(-1)).toEqual({
            kind: "system",
            text: "tool round limit (8) reached; stopping this turn",
        });
        expect(fake.calls.length).toBe(kMaxToolRounds);
        expect(client.calls.length).toBe(kMaxToolRounds);
    });

    test("complete() rejection becomes an error event and ends the turn", async () => {
        const client = new FakeClient();
        const session = new ChatSession(kLlm(), {
            ...injected(async () => {
                throw new Error("llm: HTTP 500: boom");
            }, client),
        });
        const events = await session.turn("hi");
        expect(events).toEqual([{ kind: "error", text: "llm: HTTP 500: boom" }]);
    });
});

describe("ChatSession.manualTool", () => {
    test("pushes a manual_tool_result event and agent-visible history", async () => {
        const fake = makeFakeComplete(["post-manual answer"]);
        const client = new FakeClient({ content: "stats: nodes=5", isError: false });
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        const event = await session.manualTool("stats", { deep: false });
        expect(event).toEqual({
            kind: "manual_tool_result",
            text: "(manual tool run stats isError=false)\nstats: nodes=5",
        });
        // The next turn's first complete() sees the manual run in history.
        await session.turn("now summarize");
        expect(fake.calls[0].messages.at(-2)).toEqual({
            role: "user",
            content: "[manual tool run stats]\nstats: nodes=5",
        });
    });

    test("unknown tool name reports an error event without touching the client", async () => {
        const client = new FakeClient();
        const session = new ChatSession(
            kLlm(),
            injected(async () => "x", client),
        );
        const event = await session.manualTool("nope", {});
        expect(event).toEqual({ kind: "error", text: "unknown tool nope" });
        expect(client.calls).toEqual([]);
    });
});

describe("ChatSession lifecycle", () => {
    test("reset clears transcript and history; client stays started", async () => {
        const fake = makeFakeComplete(["a1", "a2"]);
        const client = new FakeClient();
        const session = new ChatSession(kLlm(), injected(fake.complete, client));
        await session.turn("one");
        expect(session.transcript().length).toBeGreaterThan(0);
        session.reset();
        expect(session.transcript()).toEqual([]);
        await session.turn("two");
        expect(client.started).toBe(1);
        // Only system + the new user text were sent after the reset.
        expect(fake.calls[1].messages).toEqual([
            expect.objectContaining({ role: "system" }),
            { role: "user", content: "two" },
        ]);
    });

    test("a failed start is retried on the next turn instead of wedging the session", async () => {
        const fake = makeFakeComplete(["answer"]);
        const client = new FlakyStartClient(1);
        const session = new ChatSession(kLlm(), injected(fake.complete, client));

        const first = await session.turn("one");
        expect(first).toEqual([{ kind: "error", text: kStartFailure }]);
        expect(client.startCount).toBe(1);

        const second = await session.turn("two");
        expect(client.startCount).toBe(2);
        expect(second.map((event) => event.kind)).toEqual(["assistant"]);
    });

    test("a second concurrent turn is rejected as an error event and the first still completes", async () => {
        const begun = Promise.withResolvers<void>();
        const gate = Promise.withResolvers<string>();
        const session = new ChatSession(kLlm(), {
            complete: () => {
                begun.resolve();
                return gate.promise;
            },
            client: new FakeClient(),
        });

        const pending = session.turn("first");
        await begun.promise;
        // The in-flight turn still owns the session's single-turn state.
        const busy = await session.turn("second");
        expect(busy).toEqual([{ kind: "error", text: kTurnInFlightMessage }]);
        expect(session.transcript().some((event) => event.text === kTurnInFlightMessage)).toBe(
            true,
        );

        gate.resolve("first answer");
        expect(await pending).toEqual([{ kind: "assistant", text: "first answer" }]);
        // The guard released: a later turn runs normally.
        const third = await session.turn("third");
        expect(third.map((event) => event.kind)).toEqual(["assistant"]);
    });

    test("abort during complete() reports exactly 'aborted'", async () => {
        // The fake complete rejects only when its abort signal fires; the
        // begun gate makes the abort land after the controller exists.
        const begun = Promise.withResolvers<void>();
        const session = new ChatSession(kLlm(), {
            complete: (_llm, _messages, signal) => {
                const { promise, reject } = Promise.withResolvers<string>();
                signal?.addEventListener("abort", () =>
                    reject(new Error("This operation was aborted")),
                );
                begun.resolve();
                return promise;
            },
            client: new FakeClient(),
        });
        const pending = session.turn("long running");
        await begun.promise;
        session.abort();
        const events = await pending;
        expect(events).toEqual([{ kind: "error", text: "aborted" }]);
    });

    test("reconfigure: in-flight error 'chat reconfigured'; next turn gets the new llm and the client is closed + restarted", async () => {
        const begun = Promise.withResolvers<void>();
        const calls: Array<{ llm: ChatLlmConfig; messages: ChatMessage[] }> = [];
        let round = 0;
        const complete = (
            llm: ChatLlmConfig,
            messages: ChatMessage[],
            signal?: AbortSignal,
        ): Promise<string> => {
            calls.push({ llm, messages: messages.map((m) => ({ ...m })) });
            const { promise, resolve, reject } = Promise.withResolvers<string>();
            signal?.addEventListener("abort", () =>
                reject(new Error("This operation was aborted")),
            );
            if (round === 0) {
                begun.resolve(); // hang until reconfigure aborts the signal
            } else {
                resolve("second answer");
            }
            round += 1;
            return promise;
        };
        const client = new FakeClient();
        const session = new ChatSession(kLlm({ model: "old-model" }), {
            complete,
            client,
        });

        const pending = session.turn("first");
        await begun.promise;
        session.reconfigure({
            llm: kLlm({ model: "new-model" }),
            mcp: kMcp(),
        });
        const events = await pending;
        expect(events.at(-1)).toEqual({ kind: "error", text: "chat reconfigured" });
        expect(client.closed).toBe(1);

        // Next turn: the NEW llm reaches complete(), and the client was
        // restarted (deps.client is reused after close).
        await session.turn("second");
        expect(calls.length).toBe(2);
        expect(calls[1].llm.model).toBe("new-model");
        expect(client.started).toBe(2);
        // History and transcript survive the swap.
        expect(session.transcript().some((e) => e.kind === "error")).toBe(true);
    });

    test("context window: complete() receives the fitted history, not the raw one", async () => {
        const fake = makeFakeComplete(["a1", "a2"]);
        const client = new FakeClient();
        const session = new ChatSession(
            kLlm({ contextWindow: 64 }),
            injected(fake.complete, client),
        );
        await session.turn("short");
        // History now holds [system, user, assistant]; a huge new user text
        // cannot fit (window 64 < system + 256 framing) -> sent is [system,
        // truncated user], strictly shorter than history.
        const huge = "x".repeat(4096);
        const events = await session.turn(huge);
        expect(events.map((e) => e.kind)).toEqual(["assistant"]);
        const sent = fake.calls[1].messages;
        expect(sent[0].role).toBe("system");
        expect(sent.length).toBe(2);
        expect(sent[1].content.endsWith("\n[...truncated]")).toBe(true);
        expect(sent[1].content.length).toBeLessThan(huge.length);
        expect(sent[1].content).not.toContain(huge);
    });
});

describe("completeChat wire behavior", () => {
    let server: Bun.Server<undefined> | null = null;
    let lastBody: Record<string, unknown> | null = null;
    let lastHeaders: Record<string, string> | null = null;

    afterAll(() => {
        server?.stop(true);
    });

    // One-shot mock server per test: records the parsed body + headers and
    // answers via the supplied responder. Returns the base URL to POST to.
    function startServer(responder: (req: Request) => Response): string {
        server = Bun.serve({
            port: 0,
            fetch: async (req) => {
                lastBody = (await req.json()) as Record<string, unknown>;
                lastHeaders = Object.fromEntries(req.headers.entries());
                return responder(req);
            },
        });
        return `http://localhost:${server.port}/v1`;
    }

    test("posts the pinned body (trailing slash normalized) and parses choices[0].message.content", async () => {
        const url = startServer(() => Response.json({ choices: [{ message: { content: "ok" } }] }));
        // A trailing slash on baseUrl must NOT double the path slash.
        const out = await completeChat(kLlm({ baseUrl: `${url}/`, timeoutS: 2 }), [
            { role: "user", content: "hi" },
        ]);
        expect(out).toBe("ok");
        expect(lastBody).toMatchObject({ max_tokens: 2048, temperature: 0 });
        expect(Array.isArray(lastBody?.messages)).toBe(true);
    });

    test("sends model and bearer header only when configured", async () => {
        const url = startServer(() => Response.json({ choices: [{ message: { content: "m" } }] }));
        await completeChat(kLlm({ baseUrl: url, model: "qwen", apiKey: "sk-test", timeoutS: 2 }), [
            { role: "user", content: "hi" },
        ]);
        expect(lastBody?.model).toBe("qwen");
        expect(lastHeaders?.authorization).toBe("Bearer sk-test");
    });

    test("non-2xx throws 'llm: HTTP <status>: <body prefix>'", async () => {
        const url = startServer(() => new Response("server exploded", { status: 500 }));
        try {
            await completeChat(kLlm({ baseUrl: url, timeoutS: 2 }), [
                { role: "user", content: "hi" },
            ]);
            expect.unreachable();
        } catch (err) {
            expect((err as Error).message).toBe("llm: HTTP 500: server exploded");
        }
    });

    test("missing/empty choices throws the exact no-choices text", async () => {
        const url = startServer(() => Response.json({ choices: [] }));
        try {
            await completeChat(kLlm({ baseUrl: url, timeoutS: 2 }), [
                { role: "user", content: "hi" },
            ]);
            expect.unreachable();
        } catch (err) {
            expect((err as Error).message).toBe("llm: response has no choices");
        }
    });
});
