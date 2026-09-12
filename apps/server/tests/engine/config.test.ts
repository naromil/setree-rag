// Engine config tests — pure logic, no dlopen: lib path resolution,
// EngineCliOptions mapping, and the create-config document's JSON shape +
// precedence.

import { describe, expect, test } from "bun:test";
import { suffix } from "bun:ffi";

import type { Options } from "../../src/cli.ts";
import {
    createEngineConfig,
    engineCliFromOptions,
    resolveEngineLibPaths,
} from "../../src/engine/config.ts";

describe("resolveEngineLibPaths", () => {
    test("SETR_ENGINE_LIB (non-empty) wins; empty counts as not given", () => {
        expect(resolveEngineLibPaths("/repo", { SETR_ENGINE_LIB: "/x/custom.so" })).toEqual([
            "/x/custom.so",
        ]);
        expect(resolveEngineLibPaths("/repo", { SETR_ENGINE_LIB: "" })).toEqual([
            `/repo/build-release/apps/server/native/libsetr-engine.${suffix}`,
            `/repo/build/apps/server/native/libsetr-engine.${suffix}`,
        ]);
        expect(resolveEngineLibPaths("/repo", {})).toEqual([
            `/repo/build-release/apps/server/native/libsetr-engine.${suffix}`,
            `/repo/build/apps/server/native/libsetr-engine.${suffix}`,
        ]);
    });

    test("the Release-tree lib is preferred over the Debug-tree lib when both exist", () => {
        const [release, debug] = resolveEngineLibPaths("/repo", {});
        // A Debug-tree lib is ASan-instrumented and unusable under bun
        // (ADR-0026 §8), so it is the fallback, never the default.
        expect(release).toBe(`/repo/build-release/apps/server/native/libsetr-engine.${suffix}`);
        expect(debug).toBe(`/repo/build/apps/server/native/libsetr-engine.${suffix}`);
    });
});

function kOptions(overrides: Partial<Options> = {}): Options {
    return {
        dbPath: "x.db",
        flat: false,
        json: false,
        fullVectors: false,
        truncate: 60,
        help: false,
        host: false,
        mcp: false,
        inspect: false,
        port: 8123,
        openBrowser: true,
        chat: false,
        ...overrides,
    };
}

describe("engineCliFromOptions", () => {
    test("maps only the given engine fields; dbPath always set", () => {
        expect(
            engineCliFromOptions(kOptions({ llmBaseUrl: "http://llm", defaultBudget: 4096 })),
        ).toEqual({
            dbPath: "x.db",
            llmBaseUrl: "http://llm",
            defaultBudget: 4096,
        });
        expect(engineCliFromOptions(kOptions())).toEqual({ dbPath: "x.db" });
    });
});

describe("createEngineConfig — JSON shape and precedence", () => {
    test("app CLI > chat-config mcp.* ; db_path always; config_file from --config", () => {
        const doc = JSON.parse(
            createEngineConfig(
                { dbPath: "/tmp/test.db" },
                { model: "cfg-model", llmBaseUrl: "http://cfg", beta: 0.5, defaultBudget: 512 },
            ),
        ) as { config_file: string; overrides: Record<string, unknown> };
        expect(doc.config_file).toBe("");
        expect(doc.overrides).toEqual({
            db_path: "/tmp/test.db",
            model_path: "cfg-model",
            llm_base_url: "http://cfg",
            beta: 0.5,
            default_budget: 512,
        });
    });

    test("CLI fields override the chat-config fields; llm_api_key only from the CLI", () => {
        const doc = JSON.parse(
            createEngineConfig(
                { dbPath: "/tmp/test.db", llmBaseUrl: "http://cli", llmApiKey: "sk-cli" },
                { llmBaseUrl: "http://cfg", llmModel: "cfg-model" },
            ),
        ) as { overrides: Record<string, unknown> };
        expect(doc.overrides.llm_base_url).toBe("http://cli");
        expect(doc.overrides.llm_model).toBe("cfg-model");
        expect(doc.overrides.llm_api_key).toBe("sk-cli");
    });

    test("config_file carries --config; an absent cfg leaves only db_path", () => {
        const doc = JSON.parse(
            createEngineConfig(
                { dbPath: "/tmp/test.db", configPath: "/cfg/engine.json" },
                {
                    defaultBudget: 77,
                },
            ),
        ) as { config_file: string; overrides: Record<string, unknown> };
        expect(doc.config_file).toBe("/cfg/engine.json");
        expect(doc.overrides).toEqual({ db_path: "/tmp/test.db", default_budget: 77 });

        const cleared = JSON.parse(createEngineConfig({ dbPath: "/tmp/test.db" })) as {
            config_file: string;
            overrides: Record<string, unknown>;
        };
        expect(cleared.config_file).toBe("");
        expect(cleared.overrides).toEqual({ db_path: "/tmp/test.db" });
    });
});
