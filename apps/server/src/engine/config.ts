// The engine's TS-side configuration surface: the CLI fields the engine
// consumes (EngineCliOptions), their mapping from the app CLI (Options), the
// candidate shared-library paths, and the engine create-config document
// ({config_file, overrides}). Pure — no dlopen, no lifecycle; the FFI loader
// (src/engine/worker.ts) and the client (src/engine/client.ts) consume these.

import { suffix } from "bun:ffi";

import type { Options } from "../cli.ts";
import { kEngineFieldFileKeys, type EngineConfig } from "../chat/config.ts";

// Candidate library paths, in load order. SETR_ENGINE_LIB (non-empty) wins;
// otherwise the Release build tree is tried FIRST, then the Debug tree — a
// Debug-tree lib is ASan-instrumented and unusable under bun (crash at the
// C++ exception boundary — ADR-0026 §8), so it is the fallback, never the
// default when a Release tree exists.
// repoRoot is four directories up from src/engine/ (engine -> src -> server ->
// apps -> repo root).
export function resolveEngineLibPaths(
    repoRoot: string = joinUp(import.meta.dir, 4),
    env: Record<string, string | undefined> = process.env,
): string[] {
    const explicit = env["SETR_ENGINE_LIB"];
    if (explicit !== undefined && explicit !== "") return [explicit];
    return [
        `${repoRoot}/build-release/apps/server/native/libsetr-engine.${suffix}`,
        `${repoRoot}/build/apps/server/native/libsetr-engine.${suffix}`,
    ];
}

function joinUp(dir: string, levels: number): string {
    let out = dir;
    for (let i = 0; i < levels; i++) {
        out = out.slice(0, out.lastIndexOf("/"));
    }
    return out;
}

// The engine CLI fields parsed by src/cli.ts (Options), in the shape the
// EngineClient consumes. dbPath is always set (--db is required in every
// role); everything else is present only when the flag was given.
export interface EngineCliOptions {
    dbPath: string;
    configPath?: string;
    modelPath?: string;
    vocabPath?: string;
    llmBaseUrl?: string;
    llmModel?: string;
    llmApiKey?: string;
    llmTimeoutS?: number;
    beta?: number;
    tau?: number;
    defaultBudget?: number;
    maxConcurrency?: number;
    contextWindow?: number;
}

export function engineCliFromOptions(opts: Options): EngineCliOptions {
    return {
        dbPath: opts.dbPath,
        ...(opts.configPath !== undefined ? { configPath: opts.configPath } : {}),
        ...(opts.modelPath !== undefined ? { modelPath: opts.modelPath } : {}),
        ...(opts.vocabPath !== undefined ? { vocabPath: opts.vocabPath } : {}),
        ...(opts.llmBaseUrl !== undefined ? { llmBaseUrl: opts.llmBaseUrl } : {}),
        ...(opts.llmModel !== undefined ? { llmModel: opts.llmModel } : {}),
        ...(opts.llmApiKey !== undefined ? { llmApiKey: opts.llmApiKey } : {}),
        ...(opts.llmTimeoutS !== undefined ? { llmTimeoutS: opts.llmTimeoutS } : {}),
        ...(opts.beta !== undefined ? { beta: opts.beta } : {}),
        ...(opts.tau !== undefined ? { tau: opts.tau } : {}),
        ...(opts.defaultBudget !== undefined ? { defaultBudget: opts.defaultBudget } : {}),
        ...(opts.maxConcurrency !== undefined ? { maxConcurrency: opts.maxConcurrency } : {}),
        ...(opts.contextWindow !== undefined ? { contextWindow: opts.contextWindow } : {}),
    };
}

// The chat config's camel engine fields, mapped to the engine's FFI override
// keys. The overrides equal the chat-config FILE keys (config.ts
// kEngineFieldFileKeys) except model/vocab, which the engine names
// model_path/vocab_path — derived from the canonical map and typed over every
// EngineConfig field, so a new engine field must be added here (or in
// config.ts) or the build fails.
const kEngineCfgToSnake: Record<keyof EngineConfig, string> = {
    ...kEngineFieldFileKeys,
    model: "model_path",
    vocab: "vocab_path",
};

// The engine config JSON: {config_file, overrides}. Spread order gives the
// precedence app CLI > chat-config mcp.* > SETR_CONFIG/--config file >
// built-in defaults (the config FILE is resolved engine-side from
// config_file; chat-config mcp.* and the CLI land as overrides).
export function createEngineConfig(cli: EngineCliOptions, cfg?: EngineConfig): string {
    const overrides: Record<string, unknown> = { db_path: cli.dbPath };
    if (cfg !== undefined) {
        for (const [camel, value] of Object.entries(cfg)) {
            // cfg is EngineConfig-typed, so every key is in the map — no
            // fallback: an unmapped field is a compile error (a silently
            // ignored override would drop the setting).
            if (value !== undefined) {
                overrides[kEngineCfgToSnake[camel as keyof EngineConfig]] = value;
            }
        }
    }
    // CLI fields override the chat-config fields; llm_api_key comes only
    // from --llm-api-key (the maintenance key env SETR_LLM_API_KEY is read
    // engine-side).
    const cliOverrides: Record<string, unknown> = {};
    if (cli.modelPath !== undefined) cliOverrides.model_path = cli.modelPath;
    if (cli.vocabPath !== undefined) cliOverrides.vocab_path = cli.vocabPath;
    if (cli.llmBaseUrl !== undefined) cliOverrides.llm_base_url = cli.llmBaseUrl;
    if (cli.llmModel !== undefined) cliOverrides.llm_model = cli.llmModel;
    if (cli.llmApiKey !== undefined) cliOverrides.llm_api_key = cli.llmApiKey;
    if (cli.llmTimeoutS !== undefined) cliOverrides.llm_timeout_s = cli.llmTimeoutS;
    if (cli.beta !== undefined) cliOverrides.beta = cli.beta;
    if (cli.tau !== undefined) cliOverrides.tau = cli.tau;
    if (cli.defaultBudget !== undefined) cliOverrides.default_budget = cli.defaultBudget;
    if (cli.maxConcurrency !== undefined) cliOverrides.max_concurrency = cli.maxConcurrency;
    if (cli.contextWindow !== undefined) cliOverrides.context_window = cli.contextWindow;
    return JSON.stringify({
        config_file: cli.configPath ?? "",
        overrides: { ...overrides, ...cliOverrides },
    });
}
