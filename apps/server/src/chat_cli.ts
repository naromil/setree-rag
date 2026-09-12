// Interactive chat CLI (REPL) for setr-server.
// Entry: runChatCli(opts). Assumes chat-or-setup duty: index.ts routes here
// only for explicit --chat invocations (the flag is opt-in — formatting-
// flag-free runs are the one-shot inspector, runInspector, in index.ts).

import { writeFileSync } from "node:fs";

import type { Options } from "./cli.ts";
import {
    applyChatConfigField,
    kChatConfigFields,
    kDefaultChatConfigPath,
    kMaskedApiKey,
    loadChatConfig,
    resolveChatConfigPath,
    serializeChatConfig,
    type ChatConfig,
} from "./chat/config.ts";
import { ChatSession, type ChatTurnEvent } from "./chat/agent.ts";
import type { McpToolDescriptor } from "./mcp/types.ts";
import { EngineClient } from "./engine/client.ts";
import { engineCliFromOptions } from "./engine/config.ts";

const kSetupNotice =
    "no chat config found — configure the chat LLM and engine now; " +
    "saved to apps/server/chat.config.json";
const kIncompleteMessage = "config incomplete: chat.base_url is required";

function blankConfig(): ChatConfig {
    return {
        llm: { baseUrl: "", temperature: 0, maxTokens: 2048, contextWindow: 32768, timeoutS: 600 },
        mcp: {},
    };
}

function isComplete(cfg: ChatConfig): boolean {
    return cfg.llm.baseUrl !== "";
}

function fieldDisplayValue(cfg: ChatConfig, key: string): string {
    switch (key) {
        case "chat.base_url":
            return cfg.llm.baseUrl;
        case "chat.model":
            return cfg.llm.model ?? "";
        case "chat.api_key":
            return cfg.llm.apiKey !== undefined && cfg.llm.apiKey !== "" ? "<set>" : "<empty>";
        case "chat.temperature":
            return String(cfg.llm.temperature);
        case "chat.max_tokens":
            return String(cfg.llm.maxTokens);
        case "chat.context_window":
            return String(cfg.llm.contextWindow);
        case "chat.timeout_s":
            return String(cfg.llm.timeoutS);
        case "chat.system_prompt":
            return cfg.llm.systemPrompt ?? "";
        case "mcp.model":
            return cfg.mcp.model ?? "";
        case "mcp.vocab":
            return cfg.mcp.vocab ?? "";
        case "mcp.llm_base_url":
            return cfg.mcp.llmBaseUrl ?? "";
        case "mcp.llm_model":
            return cfg.mcp.llmModel ?? "";
        case "mcp.llm_timeout_s":
            return cfg.mcp.llmTimeoutS === undefined ? "" : String(cfg.mcp.llmTimeoutS);
        case "mcp.beta":
            return cfg.mcp.beta === undefined ? "" : String(cfg.mcp.beta);
        case "mcp.tau":
            return cfg.mcp.tau === undefined ? "" : String(cfg.mcp.tau);
        case "mcp.default_budget":
            return cfg.mcp.defaultBudget === undefined ? "" : String(cfg.mcp.defaultBudget);
        case "mcp.max_concurrency":
            return cfg.mcp.maxConcurrency === undefined ? "" : String(cfg.mcp.maxConcurrency);
        case "mcp.context_window":
            return cfg.mcp.contextWindow === undefined ? "" : String(cfg.mcp.contextWindow);
        default:
            return "";
    }
}

function printEvent(e: ChatTurnEvent): void {
    switch (e.kind) {
        case "assistant":
        case "tool_call":
            process.stdout.write(e.text + "\n");
            break;
        case "tool_result":
            process.stdout.write("[tool] " + e.text + "\n");
            break;
        case "manual_tool_result":
            process.stdout.write("[manual] " + e.text + "\n");
            break;
        case "system":
            process.stdout.write("[system] " + e.text + "\n");
            break;
        case "error":
            process.stdout.write("[error] " + e.text + "\n");
            break;
        case "user":
            break;
    }
}

export async function runChatCli(opts: Options): Promise<void> {
    // Single shared stdin line iterator for the REPL loop and the /config
    // editor alike — this is what makes piped (non-TTY) input work for both.
    const lines = console[Symbol.asyncIterator]();
    async function nextLine(prompt: string): Promise<string | null> {
        process.stdout.write(prompt);
        const result = await lines.next();
        if (result.done) return null;
        let text = String(result.value);
        if (text.endsWith("\n")) text = text.slice(0, text.endsWith("\r\n") ? -2 : -1);
        return text;
    }

    // One pass of the field editor over start; returns the edited config
    // (possibly still incomplete — the caller validates and saves).
    async function editConfig(start: ChatConfig): Promise<ChatConfig> {
        let edited = start;
        for (const field of kChatConfigFields) {
            const current = fieldDisplayValue(edited, field.key);
            const raw = await nextLine(`${field.prompt} [${current}]: `);
            if (raw === null || raw === "") continue;
            try {
                edited = applyChatConfigField(
                    edited,
                    field.key,
                    raw,
                    field.kind === "secret" ? kMaskedApiKey : undefined,
                );
            } catch (e) {
                const detail = e instanceof Error ? e.message : String(e);
                process.stdout.write(`invalid value: ${detail} (kept current)\n`);
            }
        }
        return edited;
    }

    const chatPath = resolveChatConfigPath(opts);
    // The REPL's save target: the resolved file when there is one, else the
    // default path the setup editor creates.
    const savePath = chatPath ?? kDefaultChatConfigPath;
    let current: ChatConfig;
    if (chatPath === undefined) {
        process.stdout.write(kSetupNotice + "\n");
        let cfg = await editConfig(blankConfig());
        if (!isComplete(cfg)) {
            process.stdout.write(kIncompleteMessage + "\n");
            cfg = await editConfig(cfg);
            if (!isComplete(cfg)) throw new Error("chat is not configured");
        }
        writeFileSync(savePath, serializeChatConfig(cfg), { mode: 0o600 });
        process.stdout.write(`config saved to ${savePath}\n`);
        current = loadChatConfig(savePath);
    } else {
        current = loadChatConfig(chatPath);
    }

    // ONE in-process engine client for the session: chat-config engine fields
    // ride along; the engine itself is created lazily on the first tool call.
    const client = new EngineClient(engineCliFromOptions(opts));
    client.updateEngineConfig(current.mcp);
    const session = new ChatSession(current.llm, { client });

    async function handleLine(line: string): Promise<"quit" | undefined> {
        const trimmed = line.trim();
        if (trimmed === "/help") {
            process.stdout.write(
                "chat REPL — type a message to chat with the LLM, or use a command:\n" +
                    "  /exit, /quit, /q    end the session\n" +
                    "  /reset              clear chat history\n" +
                    "  /tools              list the MCP tools\n" +
                    "  /tool <name> [json-args]\n" +
                    "                      run one tool manually; without json-args,\n" +
                    "                      print the tool's input schema instead\n" +
                    "  /config             edit and reload the config\n",
            );
            return undefined;
        }
        if (trimmed === "/exit" || trimmed === "/quit" || trimmed === "/q") {
            process.stdout.write("bye\n");
            await session.close();
            return "quit";
        }
        if (trimmed === "/reset") {
            session.reset();
            process.stdout.write("reset\n");
            return undefined;
        }
        if (trimmed === "/tools") {
            let tools: McpToolDescriptor[];
            try {
                tools = await session.tools();
            } catch (e) {
                const detail = e instanceof Error ? e.message : String(e);
                process.stdout.write(`[error] ${detail}\n`);
                return undefined;
            }
            if (tools.length === 0) {
                process.stdout.write("(no tools)\n");
            } else {
                for (const tool of tools) {
                    process.stdout.write(`${tool.name} — ${tool.description}\n`);
                }
            }
            return undefined;
        }
        if (trimmed === "/tool" || trimmed.startsWith("/tool ")) {
            const match = /^(\S+)(?:\s+(\S+)(?:\s+([\s\S]*))?)?$/.exec(trimmed);
            const name = match?.[2];
            if (name === undefined || name === "") {
                process.stdout.write("usage: /tool <name> [json-args]\n");
                process.stdout.write("(without json-args, prints the tool's input schema)\n");
                return undefined;
            }
            const argsText = match?.[3];
            if (argsText === undefined || argsText === "") {
                // Manual parity with the web Chat tab's pre-built args
                // template: no json-args prints the tool's input schema
                // instead of running the tool with {}.
                let tools: McpToolDescriptor[];
                try {
                    tools = await session.tools();
                } catch (e) {
                    const detail = e instanceof Error ? e.message : String(e);
                    process.stdout.write(`[error] ${detail}\n`);
                    return undefined;
                }
                const tool = tools.find((candidate) => candidate.name === name);
                if (tool === undefined) {
                    // Same error surface manualTool uses for an unknown name.
                    process.stdout.write(`[error] unknown tool ${name}\n`);
                    return undefined;
                }
                process.stdout.write(`${tool.name} — ${tool.description}\n`);
                process.stdout.write(JSON.stringify(tool.inputSchema, null, 2) + "\n");
                return undefined;
            }
            let args: unknown;
            try {
                args = JSON.parse(argsText);
            } catch (e) {
                const detail = e instanceof Error ? e.message : String(e);
                process.stdout.write(`invalid JSON arguments: ${detail}\n`);
                return undefined;
            }
            if (typeof args !== "object" || args === null || Array.isArray(args)) {
                process.stdout.write("arguments must be a JSON object\n");
                return undefined;
            }
            const ev = await session.manualTool(name, args);
            printEvent(ev);
            return undefined;
        }
        if (trimmed === "/config" || trimmed === "/config save") {
            const edited = await editConfig(current);
            if (!isComplete(edited)) {
                process.stdout.write(kIncompleteMessage + "\n");
                return undefined;
            }
            writeFileSync(savePath, serializeChatConfig(edited), { mode: 0o600 });
            current = loadChatConfig(savePath);
            session.reconfigure(current);
            process.stdout.write(`config saved to ${savePath} + reloaded\n`);
            return undefined;
        }
        if (trimmed.startsWith("/")) {
            const command = trimmed.split(/\s+/, 1)[0];
            process.stdout.write(`unknown command: ${command}\n`);
            return undefined;
        }
        const onSigint = (): void => {
            session.abort();
        };
        process.on("SIGINT", onSigint);
        try {
            await session.turn(line, (e) => printEvent(e));
        } finally {
            process.off("SIGINT", onSigint);
        }
        return undefined;
    }

    for (;;) {
        const line = await nextLine("> ");
        if (line === null) {
            await session.close();
            return;
        }
        if ((await handleLine(line)) === "quit") return;
    }
}
