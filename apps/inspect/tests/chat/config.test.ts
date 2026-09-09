// Config load/validate/serialize tests. Error strings are part of the
// contract and pinned byte-exact against apps/mcp-server/config.cpp wording.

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
    mcp: { command: "build/apps/mcp-server/setr-mcp-server", args: [] },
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
    test("minimal config fills every default", () => {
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
            expect(cfg.mcp.command).toBe("build/apps/mcp-server/setr-mcp-server");
            expect(cfg.mcp.args).toEqual([]);
            expect(cfg.mcp.initTimeoutS).toBe(120);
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
            mcp: { command: "server", args: ["--db", "e2e/setr.db"], initTimeoutS: 60 },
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

    test("missing mcp.command throws", () => {
        const path = writeConfig(JSON.stringify({ chat: kMinimal.chat, mcp: { args: [] } }));
        try {
            expect(() => loadChatConfig(path)).toThrow(
                `config file ${path}: "mcp.command" must be a non-empty string`,
            );
        } finally {
            cleanup(path);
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

    test("context_window 128 rejected", () => {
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

    test.each([
        ["timeout_s", 0, '"chat.timeout_s" must be an integer >= 1'],
        ["init_timeout_s", 0, '"mcp.init_timeout_s" must be an integer >= 1'],
    ])("%s 0 rejected", (key, value, detail) => {
        const doc =
            key === "timeout_s"
                ? { chat: { ...kMinimal.chat, timeout_s: value }, mcp: kMinimal.mcp }
                : { chat: kMinimal.chat, mcp: { ...kMinimal.mcp, init_timeout_s: value } };
        const path = writeConfig(JSON.stringify(doc));
        try {
            expect(() => loadChatConfig(path)).toThrow(`config file ${path}: ${detail}`);
        } finally {
            cleanup(path);
        }
    });

    test.each([
        ["not array", '"mcp.args" must be an array of non-empty strings'],
        [["--db", ""], '"mcp.args" must be an array of non-empty strings'],
    ])("bad mcp.args rejected", (raw, detail) => {
        const doc = { chat: kMinimal.chat, mcp: { command: "server", args: raw } };
        const path = writeConfig(JSON.stringify(doc));
        try {
            expect(() => loadChatConfig(path)).toThrow(`config file ${path}: ${detail}`);
        } finally {
            cleanup(path);
        }
    });

    test("env api_key fallback when file key absent", () => {
        const path = writeConfig(JSON.stringify(kMinimal));
        try {
            const cfg = loadChatConfig(path, { SETR_INSPECT_LLM_API_KEY: "abc" });
            expect(cfg.llm.apiKey).toBe("abc");
            const unset = loadChatConfig(path, {});
            expect(unset.llm.apiKey).toBeUndefined();
            const emptyEnv = loadChatConfig(path, { SETR_INSPECT_LLM_API_KEY: "" });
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
            const cfg = loadChatConfig(path, { SETR_INSPECT_LLM_API_KEY: "abc" });
            expect(cfg.llm.apiKey).toBe("sk-file");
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
                { SETR_INSPECT_CONFIG: "b.json" },
                () => true,
            ),
        ).toBe("a.json");
    });

    test("env non-empty beats default", () => {
        expect(resolveChatConfigPath({}, { SETR_INSPECT_CONFIG: "b.json" }, () => true)).toBe(
            "b.json",
        );
    });

    test("env empty string counts as not given", () => {
        expect(resolveChatConfigPath({}, { SETR_INSPECT_CONFIG: "" }, () => true)).toBe(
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
            mcp: { command: "server", args: [], initTimeoutS: 120 },
        });
        expect(text.endsWith("\n")).toBe(true);
        const doc = JSON.parse(text) as Record<string, unknown>;
        const chat = doc["chat"] as Record<string, unknown>;
        expect("model" in chat).toBe(false);
        expect("api_key" in chat).toBe(false);
        expect("system_prompt" in chat).toBe(false);
        expect(Object.keys(doc)).toEqual(["chat", "mcp"]);
    });

    test("mask replaces apiKey with ******** and never leaks", () => {
        const cfg: ChatConfig = {
            llm: {
                baseUrl: "u",
                apiKey: "sk-super-secret",
                temperature: 0,
                maxTokens: 1,
                contextWindow: 256,
                timeoutS: 1,
            },
            mcp: { command: "s", args: ["a"], initTimeoutS: 1 },
        };
        const masked = maskChatConfig(cfg);
        expect(masked.llm.apiKey).toBe("********");
        expect(JSON.stringify(masked)).not.toContain("sk-super-secret");
        // The original is untouched.
        expect(cfg.llm.apiKey).toBe("sk-super-secret");
        const unkeyed = maskChatConfig({
            llm: { baseUrl: "u", temperature: 0, maxTokens: 1, contextWindow: 256, timeoutS: 1 },
            mcp: { command: "s", args: [], initTimeoutS: 1 },
        });
        expect(unkeyed.llm.apiKey).toBeUndefined();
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
            ["mcp.command", "string"],
            ["mcp.args", "string"],
            ["mcp.init_timeout_s", "int"],
        ]);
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
        mcp: { command: "old-cmd", args: ["--x"], initTimeoutS: 5 },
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
        expect(applyChatConfigField(kBase, "mcp.init_timeout_s", "7").mcp.initTimeoutS).toBe(7);
    });

    test("float field parses", () => {
        expect(applyChatConfigField(kBase, "chat.temperature", "0.9").llm.temperature).toBe(0.9);
        expect(() => applyChatConfigField(kBase, "chat.temperature", "2.1")).toThrow(
            '"chat.temperature" must be a number in [0, 2]',
        );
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

    test("mcp.args comma parse trims and drops empties", () => {
        const cfg = applyChatConfigField(kBase, "mcp.args", "a, b,,c");
        expect(cfg.mcp.args).toEqual(["a", "b", "c"]);
        expect(applyChatConfigField(kBase, "mcp.args", "").mcp.args).toEqual(["--x"]);
    });

    test("returns a new object, never mutates the input", () => {
        const next = applyChatConfigField(kBase, "chat.model", "m1");
        expect(next).not.toBe(kBase);
        expect(kBase.llm.model).toBe("m0");
        expect(next.llm.temperature).toBe(0.25);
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
        expect(basename(dirname(kDefaultChatConfigPath))).toBe("inspect");
    });
});
