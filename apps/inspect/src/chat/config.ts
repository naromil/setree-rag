// Chat console configuration: strict JSON schema for the LLM + MCP settings.
// Mirrors apps/mcp-server/config.cpp — unknown keys at ANY level are errors,
// numeric gates are loud, and every failure throws
// "config file <path>: <detail>" (bare detail for applyChatConfigField).

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

export interface ChatLlmConfig {
    baseUrl: string;
    model?: string;
    apiKey?: string;
    temperature: number;
    maxTokens: number;
    contextWindow: number;
    timeoutS: number;
    systemPrompt?: string;
}

export interface ChatMcpConfig {
    command: string;
    args: string[];
    initTimeoutS: number;
}

export interface ChatConfig {
    llm: ChatLlmConfig;
    mcp: ChatMcpConfig;
}

// Masked echo of a stored API key — never a real key.
export const kMaskedApiKey = "********";
// src/chat/../../chat.config.json — the app root's config file.
export const kDefaultChatConfigPath: string = join(import.meta.dir, "..", "..", "chat.config.json");

const kChatKeys: Record<string, boolean> = {
    base_url: true,
    model: true,
    api_key: true,
    temperature: true,
    max_tokens: true,
    context_window: true,
    timeout_s: true,
    system_prompt: true,
};
const kMcpKeys: Record<string, boolean> = { command: true, args: true, init_timeout_s: true };

const kDefaults = {
    temperature: 0.0,
    maxTokens: 2048,
    contextWindow: 32768,
    timeoutS: 600,
    initTimeoutS: 120,
};

function isJsonObject(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireNumberInRange(key: string, value: unknown, lo: number, hi: number): number {
    // Non-finite rejects 1e999 (JSON.parse maps it to Infinity, like C++ out_of_range).
    if (typeof value !== "number" || !Number.isFinite(value) || value < lo || value > hi) {
        throw new Error(`"${key}" must be a number in [${lo}, ${hi}]`);
    }
    return value;
}

function requireInteger(key: string, value: unknown, min: number): number {
    if (typeof value !== "number" || !Number.isInteger(value) || value < min) {
        throw new Error(`"${key}" must be an integer >= ${min}`);
    }
    return value;
}

function requireNonEmptyString(value: unknown, name: string): string {
    if (typeof value !== "string" || value === "") {
        throw new Error(`"${name}" must be a non-empty string`);
    }
    return value;
}

function optionalString(value: unknown, name: string): string | undefined {
    if (value === undefined) return undefined;
    if (typeof value !== "string") throw new Error(`"${name}" must be a string`);
    return value === "" ? undefined : value;
}

function requireArgs(value: unknown): string[] {
    if (!Array.isArray(value) || value.some((entry) => typeof entry !== "string" || entry === "")) {
        throw new Error('"mcp.args" must be an array of non-empty strings');
    }
    return value as string[];
}

// Parses the already-JSON-parsed object. Errors carry the BARE detail text —
// loadChatConfig prefixes them with "config file <path>: "; the web settings
// POST reuses this directly and surfaces the bare detail.
export function parseChatConfigBody(raw: unknown, env = process.env): ChatConfig {
    if (!isJsonObject(raw)) throw new Error("top level must be a JSON object");
    for (const key of Object.keys(raw)) {
        if (key !== "chat" && key !== "mcp") throw new Error(`unknown key "${key}"`);
    }
    const chatRaw = raw["chat"];
    if (!isJsonObject(chatRaw)) throw new Error('"chat" must be a JSON object');
    const mcpRaw = raw["mcp"];
    if (!isJsonObject(mcpRaw)) throw new Error('"mcp" must be a JSON object');
    for (const key of Object.keys(chatRaw)) {
        if (!kChatKeys[key]) throw new Error(`unknown key "chat.${key}"`);
    }
    for (const key of Object.keys(mcpRaw)) {
        if (!kMcpKeys[key]) throw new Error(`unknown key "mcp.${key}"`);
    }

    const model = optionalString(chatRaw["model"], "chat.model");
    const fileApiKey = optionalString(chatRaw["api_key"], "chat.api_key");
    const envApiKey = env["SETR_INSPECT_LLM_API_KEY"];
    // Empty env value counts as unset; the file key always wins over env.
    const apiKey =
        fileApiKey ?? (envApiKey !== undefined && envApiKey !== "" ? envApiKey : undefined);
    const systemPrompt = optionalString(chatRaw["system_prompt"], "chat.system_prompt");

    const temperature =
        chatRaw["temperature"] === undefined
            ? kDefaults.temperature
            : requireNumberInRange("chat.temperature", chatRaw["temperature"], 0, 2);
    const maxTokens =
        chatRaw["max_tokens"] === undefined
            ? kDefaults.maxTokens
            : requireInteger("chat.max_tokens", chatRaw["max_tokens"], 1);
    const contextWindow =
        chatRaw["context_window"] === undefined
            ? kDefaults.contextWindow
            : requireInteger("chat.context_window", chatRaw["context_window"], 256);
    const timeoutS =
        chatRaw["timeout_s"] === undefined
            ? kDefaults.timeoutS
            : requireInteger("chat.timeout_s", chatRaw["timeout_s"], 1);
    const initTimeoutS =
        mcpRaw["init_timeout_s"] === undefined
            ? kDefaults.initTimeoutS
            : requireInteger("mcp.init_timeout_s", mcpRaw["init_timeout_s"], 1);

    return {
        llm: {
            baseUrl: requireNonEmptyString(chatRaw["base_url"], "chat.base_url"),
            ...(model !== undefined ? { model } : {}),
            ...(apiKey !== undefined ? { apiKey } : {}),
            temperature,
            maxTokens,
            contextWindow,
            timeoutS,
            ...(systemPrompt !== undefined ? { systemPrompt } : {}),
        },
        mcp: {
            command: requireNonEmptyString(mcpRaw["command"], "mcp.command"),
            args: requireArgs(mcpRaw["args"]),
            initTimeoutS,
        },
    };
}

export function loadChatConfig(
    path: string,
    env: Record<string, string | undefined> = process.env,
): ChatConfig {
    let raw: string;
    try {
        raw = readFileSync(path, "utf8");
    } catch (err) {
        throw new Error(`config file ${path}: cannot open file (missing or unreadable)`, {
            cause: err,
        });
    }
    let doc: unknown;
    try {
        doc = JSON.parse(raw);
    } catch (err) {
        throw new Error(`config file ${path}: JSON parse error: ${(err as SyntaxError).message}`, {
            cause: err,
        });
    }
    try {
        return parseChatConfigBody(doc as Record<string, unknown>, env);
    } catch (err) {
        throw new Error(`config file ${path}: ${(err as Error).message}`, { cause: err });
    }
}

// Precedence: explicit --config path > SETR_INSPECT_CONFIG (non-empty only) >
// the default path when it exists on disk. `exists` is injectable for tests.
export function resolveChatConfigPath(
    opts: { chatConfigPath?: string },
    env: Record<string, string | undefined> = process.env,
    exists: (path: string) => boolean = existsSync,
): string | undefined {
    if (opts.chatConfigPath !== undefined && opts.chatConfigPath !== "") return opts.chatConfigPath;
    const envPath = env["SETR_INSPECT_CONFIG"];
    if (envPath !== undefined && envPath !== "") return envPath;
    return exists(kDefaultChatConfigPath) ? kDefaultChatConfigPath : undefined;
}

export function serializeChatConfig(cfg: ChatConfig): string {
    const out = {
        chat: {
            base_url: cfg.llm.baseUrl,
            ...(cfg.llm.model !== undefined && cfg.llm.model !== ""
                ? { model: cfg.llm.model }
                : {}),
            ...(cfg.llm.apiKey !== undefined && cfg.llm.apiKey !== ""
                ? { api_key: cfg.llm.apiKey }
                : {}),
            temperature: cfg.llm.temperature,
            max_tokens: cfg.llm.maxTokens,
            context_window: cfg.llm.contextWindow,
            timeout_s: cfg.llm.timeoutS,
            ...(cfg.llm.systemPrompt !== undefined && cfg.llm.systemPrompt !== ""
                ? { system_prompt: cfg.llm.systemPrompt }
                : {}),
        },
        mcp: {
            command: cfg.mcp.command,
            args: cfg.mcp.args,
            init_timeout_s: cfg.mcp.initTimeoutS,
        },
    };
    return JSON.stringify(out, null, 2) + "\n";
}

export function maskChatConfig(cfg: ChatConfig): ChatConfig {
    return {
        llm: {
            ...cfg.llm,
            apiKey: cfg.llm.apiKey === undefined ? undefined : kMaskedApiKey,
        },
        mcp: { ...cfg.mcp, args: [...cfg.mcp.args] },
    };
}

export interface ChatConfigFieldSpec {
    key: string;
    prompt: string;
    kind: "string" | "int" | "float" | "secret";
}

// Display/edit order for the settings UI; the kind drives the input widget.
export const kChatConfigFields: ChatConfigFieldSpec[] = [
    { key: "chat.base_url", prompt: "Base URL", kind: "string" },
    { key: "chat.model", prompt: "Model", kind: "string" },
    { key: "chat.api_key", prompt: "API key", kind: "secret" },
    { key: "chat.temperature", prompt: "Temperature", kind: "float" },
    { key: "chat.max_tokens", prompt: "Max tokens", kind: "int" },
    { key: "chat.context_window", prompt: "Context window", kind: "int" },
    { key: "chat.timeout_s", prompt: "Request timeout (s)", kind: "int" },
    { key: "chat.system_prompt", prompt: "System prompt", kind: "string" },
    { key: "mcp.command", prompt: "MCP server command", kind: "string" },
    { key: "mcp.args", prompt: "MCP server args (comma-separated)", kind: "string" },
    { key: "mcp.init_timeout_s", prompt: "MCP init timeout (s)", kind: "int" },
];

// Applies one edited field. raw "" keeps the current value; priorKey is the
// kMaskedApiKey echo of a masked secret and likewise keeps the existing value.
// Returns a NEW ChatConfig — the input is never mutated.
export function applyChatConfigField(
    cfg: ChatConfig,
    key: string,
    raw: string,
    priorKey?: string,
): ChatConfig {
    const next: ChatConfig = {
        llm: { ...cfg.llm },
        mcp: { ...cfg.mcp, args: [...cfg.mcp.args] },
    };
    if (raw === "" || (priorKey !== undefined && raw === priorKey)) return next;
    switch (key) {
        case "chat.base_url":
            next.llm.baseUrl = raw;
            break;
        case "chat.model":
            next.llm.model = raw;
            break;
        case "chat.api_key":
            next.llm.apiKey = raw;
            break;
        case "chat.temperature":
            next.llm.temperature = requireNumberInRange(key, Number(raw), 0, 2);
            break;
        case "chat.max_tokens":
            next.llm.maxTokens = requireInteger(key, Number(raw), 1);
            break;
        case "chat.context_window":
            next.llm.contextWindow = requireInteger(key, Number(raw), 256);
            break;
        case "chat.timeout_s":
            next.llm.timeoutS = requireInteger(key, Number(raw), 1);
            break;
        case "chat.system_prompt":
            next.llm.systemPrompt = raw;
            break;
        case "mcp.command":
            next.mcp.command = raw;
            break;
        case "mcp.args":
            next.mcp.args = raw
                .split(",")
                .map((part) => part.trim())
                .filter((part) => part !== "");
            break;
        case "mcp.init_timeout_s":
            next.mcp.initTimeoutS = requireInteger(key, Number(raw), 1);
            break;
        default:
            throw new Error(`unknown key "${key}"`);
    }
    return next;
}
