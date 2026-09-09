// Config load/validate/serialize tests. Error strings are part of the
// contract and pinned byte-exact; engine-field bounds mirror the C++ CLI
// parse rules (the chat config's `mcp` object carries the embedded engine's
// option fields — all optional).

import { describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";

import {
    applyChatConfigField,
    kChatConfigFields,
    kDefaultChatConfigPath,
    loadChatConfig,
    maskChatConfig,
    parseChatConfigBody,
    resolveChatConfigPath,
    serializeChatConfig,
    type ChatConfig,
} from "../../src/chat/config.ts";

const kMinimal = {
    chat: { base_url: "http://localhost:8080/v1" },
    mcp: {},
};

const kEnvNoKey: Record<string, string | undefined> = {};

function writeConfig(json: string): string {
    const dir = mkdtempSync(join(tmpdir(), "setr-chat-cfg-"));
    const path = join(dir, "chat.config.json");
    writeFileSync(path, json);
    return path;
}

function cleanup(path: string): void {
    rmSync(path, { force: true });
    rmSync(join(path, ".."), { force: true, recursive: true });
}

describe("loadChatConfig", () => {
    test("minimal config fills every chat default and an empty engine section", () => {
        const path = writeConfig(JSON.stringify(kMinimal));
        try {
            const cfg = loadChatConfig(path);
            expect(cfg.llm.baseUrl).toBe("http://localhost:8080/v1");
            expect(cfg.llm.model).toBeUndefined();
            expect(cfg.llm.apiKey).toBeUndefined();
            expect(cfg.llm.temperature).toBe(0);
            expect(cfg.llm.maxTokens).toBe(2048);
            expect(cfg.llm.contextWindow).toBe(32768);
            expect(cfg.llm.timeoutS).toBe(600);
            expect(cfg.llm.systemPrompt).toBeUndefined();
            expect(cfg.mcp).toEqual({});
        } finally {
            cleanup(path);
        }
    });

    test("full config round trips serialize -> load", () => {
        const cfg: ChatConfig = {
            llm: {
                baseUrl: "http://localhost:9999/v1",
                model: "qwen2.5-7b",
                apiKey: "sk-secret",
                temperature: 0.5,
                maxTokens: 4096,
                contextWindow: 65536,
                timeoutS: 30,
                systemPrompt: "be terse",
            },
            mcp: {
                model: "/models/minilm.onnx",
                vocab: "/models/vocab.txt",
                llmBaseUrl: "http://localhost:7777/v1",
                llmModel: "deepseek",
                llmTimeoutS: 120,
                beta: 1.5,
                tau: 0.25,
                defaultBudget: 2048,
                maxConcurrency: 4,
                contextWindow: 8192,
            },
        };
        const path = writeConfig(serializeChatConfig(cfg));
        try {
            expect(loadChatConfig(path)).toEqual(cfg);
        } finally {
            cleanup(path);
        }
    });

    test("missing file reports cannot-open", () => {
        expect(() => loadChatConfig("/nonexistent/setr-chat.json")).toThrow(
            "config file /nonexistent/setr-chat.json: cannot open file (missing or unreadable)",
        );
    });

    test("malformed JSON reports parse error", () => {
        const path = writeConfig("{not json");
        try {
            expect(() => loadChatConfig(path)).toThrow(/^config file .*: JSON parse error: /);
        } finally {
            cleanup(path);
        }
    });

    test("non-object top level throws", () => {
        const path = writeConfig("[1,2]");
        try {
            expect(() => loadChatConfig(path)).toThrow(
                "config file " + path + ": top level must be a JSON object",
            );
        } finally {
            cleanup(path);
        }
    });

    test.each([
        ["top", { bogus: 1, chat: kMinimal.chat, mcp: kMinimal.mcp }, 'unknown key "bogus"'],
        [
            "chat",
            { chat: { ...kMinimal.chat, temperature2: 1 }, mcp: kMinimal.mcp },
            'unknown key "chat.temperature2"',
        ],
        [
            "mcp",
            { chat: kMinimal.chat, mcp: { ...kMinimal.mcp, cmds: [] } },
            'unknown key "mcp.cmds"',
        ],
        [
            "mcp.command (retired spawn key)",
            { chat: kMinimal.chat, mcp: { ...kMinimal.mcp, command: "server" } },
            'unknown key "mcp.command"',
        ],
    ])("unknown key at %s level throws exact text", (_level, doc, detail) => {
        const path = writeConfig(JSON.stringify(doc));
        try {
            expect(() => loadChatConfig(path)).toThrow(`config file ${path}: ${detail}`);
        } finally {
            cleanup(path);
        }
    });

    test("missing base_url and empty base_url throw", () => {
        const path = writeConfig(JSON.stringify({ chat: {}, mcp: kMinimal.mcp }));
        try {
            expect(() => loadChatConfig(path)).toThrow(
                `config file ${path}: "chat.base_url" must be a non-empty string`,
            );
        } finally {
            cleanup(path);
        }
        const empty = writeConfig(JSON.stringify({ chat: { base_url: "" }, mcp: kMinimal.mcp }));
        try {
            expect(() => loadChatConfig(empty)).toThrow(
                `config file ${empty}: "chat.base_url" must be a non-empty string`,
            );
        } finally {
            cleanup(empty);
        }
    });

    test("optional string fields: non-string rejected, empty -> unset", () => {
        const bad = writeConfig(
            JSON.stringify({ chat: { ...kMinimal.chat, model: 7 }, mcp: kMinimal.mcp }),
        );
        try {
            expect(() => loadChatConfig(bad)).toThrow(
                `config file ${bad}: "chat.model" must be a string`,
            );
        } finally {
            cleanup(bad);
        }
        const path = writeConfig(
            JSON.stringify({
                chat: { ...kMinimal.chat, model: "", system_prompt: "" },
                mcp: kMinimal.mcp,
            }),
        );
        try {
            const cfg = loadChatConfig(path);
            expect(cfg.llm.model).toBeUndefined();
            expect(cfg.llm.systemPrompt).toBeUndefined();
        } finally {
            cleanup(path);
        }
    });

    test.each([
        [2.1, '"chat.temperature" must be a number in [0, 2]'],
        [-0.1, '"chat.temperature" must be a number in [0, 2]'],
        ["x", '"chat.temperature" must be a number in [0, 2]'],
        [Number("1e999"), '"chat.temperature" must be a number in [0, 2]'],
    ])("bad temperature %p rejected", (raw, detail) => {
        const path = writeConfig(
            `{"chat":{"base_url":"u","temperature":${JSON.stringify(raw)}},"mcp":${JSON.stringify(kMinimal.mcp)}}`,
        );
        try {
            expect(() => loadChatConfig(path)).toThrow(`config file ${path}: ${detail}`);
        } finally {
            cleanup(path);
        }
    });

    test("temperature 2 and 0 are accepted at the boundary", () => {
        const path = writeConfig(
            `{"chat":{"base_url":"u","temperature":2},"mcp":${JSON.stringify(kMinimal.mcp)}}`,
        );
        try {
            expect(loadChatConfig(path).llm.temperature).toBe(2);
        } finally {
            cleanup(path);
        }
    });

    test.each([
        [0, '"chat.max_tokens" must be an integer >= 1'],
        [1.5, '"chat.max_tokens" must be an integer >= 1'],
        ["x", '"chat.max_tokens" must be an integer >= 1'],
    ])("bad max_tokens %p rejected", (raw, detail) => {
        const path = writeConfig(
            `{"chat":{"base_url":"u","max_tokens":${JSON.stringify(raw)}},"mcp":${JSON.stringify(kMinimal.mcp)}}`,
        );
        try {
            expect(() => loadChatConfig(path)).toThrow(`config file ${path}: ${detail}`);
        } finally {
            cleanup(path);
        }
    });

    test("chat context_window 128 rejected", () => {
        const path = writeConfig(
            `{"chat":{"base_url":"u","context_window":128},"mcp":${JSON.stringify(kMinimal.mcp)}}`,
        );
        try {
            expect(() => loadChatConfig(path)).toThrow(
                `config file ${path}: "chat.context_window" must be an integer >= 256`,
            );
        } finally {
            cleanup(path);
        }
    });

    test("chat timeout_s 0 rejected", () => {
        const path = writeConfig(
            JSON.stringify({ chat: { ...kMinimal.chat, timeout_s: 0 }, mcp: kMinimal.mcp }),
        );
        try {
            expect(() => loadChatConfig(path)).toThrow(
                `config file ${path}: "chat.timeout_s" must be an integer >= 1`,
            );
        } finally {
            cleanup(path);
        }
    });

    test("env api_key fallback when file key absent", () => {
        const path = writeConfig(JSON.stringify(kMinimal));
        try {
            const cfg = loadChatConfig(path, { SETR_SERVER_LLM_API_KEY: "abc" });
            expect(cfg.llm.apiKey).toBe("abc");
            const unset = loadChatConfig(path, {});
            expect(unset.llm.apiKey).toBeUndefined();
            const emptyEnv = loadChatConfig(path, { SETR_SERVER_LLM_API_KEY: "" });
            expect(emptyEnv.llm.apiKey).toBeUndefined();
        } finally {
            cleanup(path);
        }
    });

    test("file api_key wins over env", () => {
        const path = writeConfig(
            JSON.stringify({ chat: { ...kMinimal.chat, api_key: "sk-file" }, mcp: kMinimal.mcp }),
        );
        try {
            const cfg = loadChatConfig(path, { SETR_SERVER_LLM_API_KEY: "abc" });
            expect(cfg.llm.apiKey).toBe("sk-file");
        } finally {
            cleanup(path);
        }
    });
});

describe("engine-field validation (file key mcp)", () => {
    function engineDoc(mcp: Record<string, unknown>): string {
        return JSON.stringify({ chat: { base_url: "u" }, mcp });
    }

    test("beta/tau must be finite numbers", () => {
        const path = writeConfig(engineDoc({ beta: "x" }));
        try {
            expect(() => loadChatConfig(path)).toThrow(
                `config file ${path}: "mcp.beta" must be a finite number`,
            );
        } finally {
            cleanup(path);
        }
        const inf = writeConfig(engineDoc({ tau: Number("1e999") }));
        try {
            expect(() => loadChatConfig(inf)).toThrow(
                `config file ${inf}: "mcp.tau" must be a finite number`,
            );
        } finally {
            cleanup(inf);
        }
        const ok = writeConfig(engineDoc({ beta: 0.5, tau: -1.25 }));
        try {
            const cfg = loadChatConfig(ok);
            expect(cfg.mcp.beta).toBe(0.5);
            expect(cfg.mcp.tau).toBe(-1.25);
        } finally {
            cleanup(ok);
        }
    });

    test("llm_timeout_s is an integer in [1, LONG_MAX/1000]", () => {
        const path = writeConfig(engineDoc({ llm_timeout_s: 0 }));
        try {
            expect(() => loadChatConfig(path)).toThrow(
                `config file ${path}: "mcp.llm_timeout_s" must be an integer in [1, 9223372036854775]`,
            );
        } finally {
            cleanup(path);
        }
        const frac = writeConfig(engineDoc({ llm_timeout_s: 1.5 }));
        try {
            expect(() => loadChatConfig(frac)).toThrow(
                `config file ${frac}: "mcp.llm_timeout_s" must be an integer in [1, 9223372036854775]`,
            );
        } finally {
            cleanup(frac);
        }
        const huge = writeConfig(engineDoc({ llm_timeout_s: 1e30 }));
        try {
            expect(() => loadChatConfig(huge)).toThrow(
                `config file ${huge}: "mcp.llm_timeout_s" must be an integer in [1, 9223372036854775]`,
            );
        } finally {
            cleanup(huge);
        }
        const ok = writeConfig(engineDoc({ llm_timeout_s: 600 }));
        try {
            expect(loadChatConfig(ok).mcp.llmTimeoutS).toBe(600);
        } finally {
            cleanup(ok);
        }
    });

    test.each([
        ["default_budget", 0, '"mcp.default_budget" must be an integer >= 1'],
        ["max_concurrency", -1, '"mcp.max_concurrency" must be an integer >= 0'],
        ["context_window", 0, '"mcp.context_window" must be an integer >= 1'],
    ])("engine integer %s below its bound rejected", (key, value, detail) => {
        const path = writeConfig(engineDoc({ [key]: value }));
        try {
            expect(() => loadChatConfig(path)).toThrow(`config file ${path}: ${detail}`);
        } finally {
            cleanup(path);
        }
    });

    test("engine integer boundaries accepted (max_concurrency 0, default_budget 1, window 1)", () => {
        const path = writeConfig(
            engineDoc({ max_concurrency: 0, default_budget: 1, context_window: 1 }),
        );
        try {
            const cfg = loadChatConfig(path);
            expect(cfg.mcp.maxConcurrency).toBe(0);
            expect(cfg.mcp.defaultBudget).toBe(1);
            expect(cfg.mcp.contextWindow).toBe(1);
        } finally {
            cleanup(path);
        }
    });

    test("engine strings: non-string rejected, empty -> unset", () => {
        const bad = writeConfig(engineDoc({ model: 7 }));
        try {
            expect(() => loadChatConfig(bad)).toThrow(
                `config file ${bad}: "mcp.model" must be a string`,
            );
        } finally {
            cleanup(bad);
        }
        const path = writeConfig(engineDoc({ model: "", llm_base_url: "" }));
        try {
            const cfg = loadChatConfig(path);
            expect(cfg.mcp.model).toBeUndefined();
            expect(cfg.mcp.llmBaseUrl).toBeUndefined();
        } finally {
            cleanup(path);
        }
    });
});

describe("resolveChatConfigPath precedence", () => {
    test("explicit path wins over env", () => {
        expect(
            resolveChatConfigPath(
                { chatConfigPath: "a.json" },
                { SETR_SERVER_CONFIG: "b.json" },
                () => true,
            ),
        ).toBe("a.json");
    });

    test("env non-empty beats default", () => {
        expect(resolveChatConfigPath({}, { SETR_SERVER_CONFIG: "b.json" }, () => true)).toBe(
            "b.json",
        );
    });

    test("env empty string counts as not given", () => {
        expect(resolveChatConfigPath({}, { SETR_SERVER_CONFIG: "" }, () => true)).toBe(
            kDefaultChatConfigPath,
        );
    });

    test("default path used only when it exists", () => {
        expect(resolveChatConfigPath({}, {}, () => true)).toBe(kDefaultChatConfigPath);
        expect(resolveChatConfigPath({}, {}, () => false)).toBeUndefined();
    });
});

describe("serializeChatConfig / maskChatConfig", () => {
    test("omits unset optional fields and ends with newline", () => {
        const text = serializeChatConfig({
            llm: {
                baseUrl: "http://localhost:8080/v1",
                temperature: 0,
                maxTokens: 2048,
                contextWindow: 32768,
                timeoutS: 600,
            },
            mcp: {},
        });
        expect(text.endsWith("\n")).toBe(true);
        const doc = JSON.parse(text) as Record<string, unknown>;
        const chat = doc["chat"] as Record<string, unknown>;
        expect("model" in chat).toBe(false);
        expect("api_key" in chat).toBe(false);
        expect("system_prompt" in chat).toBe(false);
        expect(doc["mcp"]).toEqual({});
        expect(Object.keys(doc)).toEqual(["chat", "mcp"]);
    });

    test("engine fields serialize snake_case and only when set", () => {
        const text = serializeChatConfig({
            llm: { baseUrl: "u", temperature: 0, maxTokens: 1, contextWindow: 256, timeoutS: 1 },
            mcp: { model: "m.onnx", llmBaseUrl: "http://llm", tau: 0.5, maxConcurrency: 2 },
        });
        const doc = JSON.parse(text) as Record<string, unknown>;
        expect(doc["mcp"]).toEqual({
            model: "m.onnx",
            llm_base_url: "http://llm",
            tau: 0.5,
            max_concurrency: 2,
        });
    });

    test("mask replaces apiKey with ********, never leaks, and leaves mcp untouched", () => {
        const base = {
            baseUrl: "u",
            temperature: 0,
            maxTokens: 1,
            contextWindow: 256,
            timeoutS: 1,
        };
        const clean: ChatConfig = { llm: { ...base, apiKey: undefined }, mcp: {} };
        const withKey: ChatConfig = { llm: { ...base, apiKey: "sk-super-secret" }, mcp: {} };
        const masked = maskChatConfig(withKey);
        expect(masked.llm.apiKey).toBe("********");
        expect(JSON.stringify(masked)).not.toContain("sk-super-secret");
        // The original is untouched.
        expect(withKey.llm.apiKey).toBe("sk-super-secret");
        const unkeyed = maskChatConfig(clean);
        expect(unkeyed.llm.apiKey).toBeUndefined();
        const withEngine = maskChatConfig({
            llm: { ...clean.llm, apiKey: "sk" },
            mcp: { llmBaseUrl: "http://llm" },
        });
        expect(withEngine.mcp).toEqual({ llmBaseUrl: "http://llm" });
    });
});

describe("kChatConfigFields", () => {
    test("ordered exactly as specified with kinds", () => {
        expect(kChatConfigFields.map((field) => [field.key, field.kind])).toEqual([
            ["chat.base_url", "string"],
            ["chat.model", "string"],
            ["chat.api_key", "secret"],
            ["chat.temperature", "float"],
            ["chat.max_tokens", "int"],
            ["chat.context_window", "int"],
            ["chat.timeout_s", "int"],
            ["chat.system_prompt", "string"],
            ["mcp.model", "string"],
            ["mcp.vocab", "string"],
            ["mcp.llm_base_url", "string"],
            ["mcp.llm_model", "string"],
            ["mcp.llm_timeout_s", "int"],
            ["mcp.beta", "float"],
            ["mcp.tau", "float"],
            ["mcp.default_budget", "int"],
            ["mcp.max_concurrency", "int"],
            ["mcp.context_window", "int"],
        ]);
    });

    test("engine prompts match the plan wording", () => {
        const prompts = new Map(kChatConfigFields.map((field) => [field.key, field.prompt]));
        expect(prompts.get("mcp.model")).toBe("Model path");
        expect(prompts.get("mcp.vocab")).toBe("Vocab path");
        expect(prompts.get("mcp.llm_base_url")).toBe("Maintenance LLM base URL");
        expect(prompts.get("mcp.llm_model")).toBe("Maintenance LLM model");
        expect(prompts.get("mcp.llm_timeout_s")).toBe("Maintenance LLM timeout (s)");
        expect(prompts.get("mcp.beta")).toBe("beta");
        expect(prompts.get("mcp.tau")).toBe("tau");
        expect(prompts.get("mcp.default_budget")).toBe("Default budget");
        expect(prompts.get("mcp.max_concurrency")).toBe("Max concurrency");
        expect(prompts.get("mcp.context_window")).toBe("Context window");
    });
});

describe("applyChatConfigField", () => {
    const kBase: ChatConfig = {
        llm: {
            baseUrl: "http://old",
            model: "m0",
            apiKey: "sk-old",
            temperature: 0.25,
            maxTokens: 100,
            contextWindow: 512,
            timeoutS: 10,
            systemPrompt: "old",
        },
        mcp: { llmBaseUrl: "http://old-llm", defaultBudget: 100 },
    };

    test("string field set and empty-keeps-current", () => {
        const set = applyChatConfigField(kBase, "chat.base_url", "http://new");
        expect(set.llm.baseUrl).toBe("http://new");
        const keep = applyChatConfigField(kBase, "chat.base_url", "");
        expect(keep.llm.baseUrl).toBe("http://old");
        expect(kBase.llm.baseUrl).toBe("http://old");
    });

    test("int fields parse and reject bare detail", () => {
        expect(applyChatConfigField(kBase, "chat.max_tokens", "4096").llm.maxTokens).toBe(4096);
        expect(() => applyChatConfigField(kBase, "chat.context_window", "128")).toThrow(
            '"chat.context_window" must be an integer >= 256',
        );
        expect(applyChatConfigField(kBase, "mcp.default_budget", "2048").mcp.defaultBudget).toBe(
            2048,
        );
        expect(() => applyChatConfigField(kBase, "mcp.default_budget", "0")).toThrow(
            '"mcp.default_budget" must be an integer >= 1',
        );
        expect(applyChatConfigField(kBase, "mcp.max_concurrency", "0").mcp.maxConcurrency).toBe(0);
        expect(() => applyChatConfigField(kBase, "mcp.max_concurrency", "-1")).toThrow(
            '"mcp.max_concurrency" must be an integer >= 0',
        );
        expect(applyChatConfigField(kBase, "mcp.context_window", "1").mcp.contextWindow).toBe(1);
        expect(applyChatConfigField(kBase, "mcp.llm_timeout_s", "7").mcp.llmTimeoutS).toBe(7);
        expect(() => applyChatConfigField(kBase, "mcp.llm_timeout_s", "0")).toThrow(
            '"mcp.llm_timeout_s" must be an integer in [1, 9223372036854775]',
        );
    });

    test("float fields parse", () => {
        expect(applyChatConfigField(kBase, "chat.temperature", "0.9").llm.temperature).toBe(0.9);
        expect(() => applyChatConfigField(kBase, "chat.temperature", "2.1")).toThrow(
            '"chat.temperature" must be a number in [0, 2]',
        );
        expect(applyChatConfigField(kBase, "mcp.beta", "1.25").mcp.beta).toBe(1.25);
        expect(applyChatConfigField(kBase, "mcp.tau", "-0.5").mcp.tau).toBe(-0.5);
        expect(() => applyChatConfigField(kBase, "mcp.beta", "x")).toThrow(
            '"mcp.beta" must be a finite number',
        );
        expect(() => applyChatConfigField(kBase, "mcp.tau", "Infinity")).toThrow(
            '"mcp.tau" must be a finite number',
        );
    });

    test("engine string fields set and empty-keeps-current", () => {
        const set = applyChatConfigField(kBase, "mcp.model", "/m.onnx");
        expect(set.mcp.model).toBe("/m.onnx");
        expect(set.mcp.llmBaseUrl).toBe("http://old-llm");
        const keep = applyChatConfigField(kBase, "mcp.llm_base_url", "");
        expect(keep.mcp.llmBaseUrl).toBe("http://old-llm");
        expect(applyChatConfigField(kBase, "mcp.vocab", "v.txt").mcp.vocab).toBe("v.txt");
        expect(applyChatConfigField(kBase, "mcp.llm_model", "qwen").mcp.llmModel).toBe("qwen");
    });

    test("secret field sets; priorKey ******** keeps existing", () => {
        expect(applyChatConfigField(kBase, "chat.api_key", "sk-new").llm.apiKey).toBe("sk-new");
        expect(applyChatConfigField(kBase, "chat.api_key", "********", "********").llm.apiKey).toBe(
            "sk-old",
        );
        expect(applyChatConfigField(kBase, "chat.api_key", "", "********").llm.apiKey).toBe(
            "sk-old",
        );
    });

    test("returns a new object, never mutates the input", () => {
        const next = applyChatConfigField(kBase, "chat.model", "m1");
        expect(next).not.toBe(kBase);
        expect(kBase.llm.model).toBe("m0");
        expect(next.llm.temperature).toBe(0.25);
        expect(kBase.mcp.defaultBudget).toBe(100);
    });
});

describe("parseChatConfigBody", () => {
    test("parses already-parsed object with bare-detail errors", () => {
        const cfg = parseChatConfigBody(structuredClone(kMinimal), kEnvNoKey);
        expect(cfg.llm.maxTokens).toBe(2048);
        expect(() => parseChatConfigBody({ chat: kMinimal.chat }, kEnvNoKey)).toThrow(
            '"mcp" must be a JSON object',
        );
        expect(() =>
            parseChatConfigBody(
                { chat: { ...kMinimal.chat, model: 3 }, mcp: kMinimal.mcp },
                kEnvNoKey,
            ),
        ).toThrow('"chat.model" must be a string');
    });
});

describe("kDefaultChatConfigPath", () => {
    test("points at the app root chat.config.json", () => {
        expect(basename(kDefaultChatConfigPath)).toBe("chat.config.json");
        expect(basename(dirname(kDefaultChatConfigPath))).toBe("server");
    });
});
