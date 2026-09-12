// Chat console configuration: strict JSON schema for the chat LLM + the
// embedded engine settings (file key `mcp` — the engine's option fields, all
// optional; unknown keys at ANY level are errors, numeric gates are loud, and
// every failure throws "config file <path>: <detail>" (bare detail for
// applyChatConfigField). Bounds mirror the C++ CLI parse rules; the engine
// merges these under the app's CLI flags (see src/engine/config.ts
// createEngineConfig).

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

// The embedded engine's option fields (chat config file key `mcp`). Every
// field is optional: absent/empty = not given, so the app CLI flags or the
// engine's own defaults win (precedence: app CLI > chat-config mcp.* >
// SETR_CONFIG/--config file > built-in defaults).
export interface EngineConfig {
    model?: string; // ONNX embedding model path
    vocab?: string; // tokenizer vocab path
    llmBaseUrl?: string; // maintenance LLM base URL (enables build/trigger_maintain)
    llmModel?: string; // maintenance LLM model id
    llmTimeoutS?: number; // whole-request wall-clock bound, seconds
    beta?: number; // capability beta
    tau?: number; // capability tau
    defaultBudget?: number; // retrieve budget when the tool omits it, >= 1
    maxConcurrency?: number; // build-tree LLM in-flight calls per level, >= 0
    contextWindow?: number; // Target LLM input context-window size, >= 1
}

export interface ChatConfig {
    llm: ChatLlmConfig;
    mcp: EngineConfig;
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
const kMcpKeys: Record<string, boolean> = {
    model: true,
    vocab: true,
    llm_base_url: true,
    llm_model: true,
    llm_timeout_s: true,
    beta: true,
    tau: true,
    default_budget: true,
    max_concurrency: true,
    context_window: true,
};

const kDefaults = {
    temperature: 0.0,
    maxTokens: 2048,
    contextWindow: 32768,
    timeoutS: 600,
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

function requireFiniteNumber(key: string, value: unknown): number {
    if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new Error(`"${key}" must be a finite number`);
    }
    return value;
}

function requireInteger(key: string, value: unknown, min: number): number {
    if (typeof value !== "number" || !Number.isInteger(value) || value < min) {
        throw new Error(`"${key}" must be an integer >= ${min}`);
    }
    return value;
}

// llm_timeout_s: integer in [1, LONG_MAX / 1000]. The C++ cap 9223372036854775
// is not representable as a JS double, so the comparison uses its nearest
// double (9223372036854776) while the pinned message carries the exact C++
// cap — an off-by-one at the very top of the range, far beyond 2^53 where
// JSON numbers are already lossy (recorded JSON divergence).
const kLlmTimeoutMaxDouble = 9_223_372_036_854_776;
const kLlmTimeoutMessage = (key: string): string =>
    `"${key}" must be an integer in [1, 9223372036854775]`;

function requireTimeoutSeconds(key: string, value: unknown): number {
    if (typeof value !== "number" || !Number.isInteger(value) || value < 1) {
        throw new Error(kLlmTimeoutMessage(key));
    }
    if (value > kLlmTimeoutMaxDouble) {
        throw new Error(kLlmTimeoutMessage(key));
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
    const envApiKey = env["SETR_SERVER_LLM_API_KEY"];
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

    // Engine fields (file key `mcp`): all optional; bounds mirror the C++ CLI
    // parse rules (llm_timeout_s caps at LONG_MAX / 1000).
    const mcpModel = optionalString(mcpRaw["model"], "mcp.model");
    const mcpVocab = optionalString(mcpRaw["vocab"], "mcp.vocab");
    const mcpLlmBaseUrl = optionalString(mcpRaw["llm_base_url"], "mcp.llm_base_url");
    const mcpLlmModel = optionalString(mcpRaw["llm_model"], "mcp.llm_model");
    const llmTimeoutS =
        mcpRaw["llm_timeout_s"] === undefined
            ? undefined
            : requireTimeoutSeconds("mcp.llm_timeout_s", mcpRaw["llm_timeout_s"]);
    const beta =
        mcpRaw["beta"] === undefined ? undefined : requireFiniteNumber("mcp.beta", mcpRaw["beta"]);
    const tau =
        mcpRaw["tau"] === undefined ? undefined : requireFiniteNumber("mcp.tau", mcpRaw["tau"]);
    const defaultBudget =
        mcpRaw["default_budget"] === undefined
            ? undefined
            : requireInteger("mcp.default_budget", mcpRaw["default_budget"], 1);
    const maxConcurrency =
        mcpRaw["max_concurrency"] === undefined
            ? undefined
            : requireInteger("mcp.max_concurrency", mcpRaw["max_concurrency"], 0);
    const mcpContextWindow =
        mcpRaw["context_window"] === undefined
            ? undefined
            : requireInteger("mcp.context_window", mcpRaw["context_window"], 1);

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
            ...(mcpModel !== undefined ? { model: mcpModel } : {}),
            ...(mcpVocab !== undefined ? { vocab: mcpVocab } : {}),
            ...(mcpLlmBaseUrl !== undefined ? { llmBaseUrl: mcpLlmBaseUrl } : {}),
            ...(mcpLlmModel !== undefined ? { llmModel: mcpLlmModel } : {}),
            ...(llmTimeoutS !== undefined ? { llmTimeoutS } : {}),
            ...(beta !== undefined ? { beta } : {}),
            ...(tau !== undefined ? { tau } : {}),
            ...(defaultBudget !== undefined ? { defaultBudget } : {}),
            ...(maxConcurrency !== undefined ? { maxConcurrency } : {}),
            ...(mcpContextWindow !== undefined ? { contextWindow: mcpContextWindow } : {}),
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

// Precedence: explicit --config path > SETR_SERVER_CONFIG (non-empty only) >
// the default path when it exists on disk. `exists` is injectable for tests.
export function resolveChatConfigPath(
    opts: { chatConfigPath?: string },
    env: Record<string, string | undefined> = process.env,
    exists: (path: string) => boolean = existsSync,
): string | undefined {
    if (opts.chatConfigPath !== undefined && opts.chatConfigPath !== "") return opts.chatConfigPath;
    const envPath = env["SETR_SERVER_CONFIG"];
    if (envPath !== undefined && envPath !== "") return envPath;
    return exists(kDefaultChatConfigPath) ? kDefaultChatConfigPath : undefined;
}

// The canonical engine-field key map: each camel EngineConfig field (the
// in-memory and web-settings-wire shape) -> its chat-config FILE key.
// Typed over every EngineConfig field, so adding a field without a map entry
// here (or in engine/config.ts's FFI derivation) is a compile error — no
// silent pass-through. serializeChatConfig (here) and agent.ts's web-settings
// wire map consume it directly; engine/config.ts derives its FFI override keys
// from it (only model/vocab differ there, as model_path/vocab_path).
export const kEngineFieldFileKeys: Record<keyof EngineConfig, string> = {
    model: "model",
    vocab: "vocab",
    llmBaseUrl: "llm_base_url",
    llmModel: "llm_model",
    llmTimeoutS: "llm_timeout_s",
    beta: "beta",
    tau: "tau",
    defaultBudget: "default_budget",
    maxConcurrency: "max_concurrency",
    contextWindow: "context_window",
};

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
        mcp: Object.fromEntries(
            Object.entries(cfg.mcp)
                .filter(([, value]) => value !== undefined)
                // cfg.mcp is EngineConfig-typed, so its keys are exactly the
                // map's keys — no fallback: a missing entry is a compile error.
                .map(([key, value]) => [kEngineFieldFileKeys[key as keyof EngineConfig], value]),
        ),
    };
    return JSON.stringify(out, null, 2) + "\n";
}

export function maskChatConfig(cfg: ChatConfig): ChatConfig {
    return {
        llm: {
            ...cfg.llm,
            apiKey: cfg.llm.apiKey === undefined ? undefined : kMaskedApiKey,
        },
        // No secret lives in mcp — the maintenance key comes from the engine
        // side (SETR_LLM_API_KEY / --llm-api-key), so mcp passes through.
        mcp: { ...cfg.mcp },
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
    { key: "mcp.model", prompt: "Model path", kind: "string" },
    { key: "mcp.vocab", prompt: "Vocab path", kind: "string" },
    { key: "mcp.llm_base_url", prompt: "Maintenance LLM base URL", kind: "string" },
    { key: "mcp.llm_model", prompt: "Maintenance LLM model", kind: "string" },
    { key: "mcp.llm_timeout_s", prompt: "Maintenance LLM timeout (s)", kind: "int" },
    { key: "mcp.beta", prompt: "beta", kind: "float" },
    { key: "mcp.tau", prompt: "tau", kind: "float" },
    { key: "mcp.default_budget", prompt: "Default budget", kind: "int" },
    { key: "mcp.max_concurrency", prompt: "Max concurrency", kind: "int" },
    { key: "mcp.context_window", prompt: "Context window", kind: "int" },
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
        mcp: { ...cfg.mcp },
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
        case "mcp.model":
            next.mcp.model = raw;
            break;
        case "mcp.vocab":
            next.mcp.vocab = raw;
            break;
        case "mcp.llm_base_url":
            next.mcp.llmBaseUrl = raw;
            break;
        case "mcp.llm_model":
            next.mcp.llmModel = raw;
            break;
        case "mcp.llm_timeout_s":
            next.mcp.llmTimeoutS = requireTimeoutSeconds(key, Number(raw));
            break;
        case "mcp.beta":
            next.mcp.beta = requireFiniteNumber(key, Number(raw));
            break;
        case "mcp.tau":
            next.mcp.tau = requireFiniteNumber(key, Number(raw));
            break;
        case "mcp.default_budget":
            next.mcp.defaultBudget = requireInteger(key, Number(raw), 1);
            break;
        case "mcp.max_concurrency":
            next.mcp.maxConcurrency = requireInteger(key, Number(raw), 0);
            break;
        case "mcp.context_window":
            next.mcp.contextWindow = requireInteger(key, Number(raw), 1);
            break;
        default:
            throw new Error(`unknown key "${key}"`);
    }
    return next;
}
