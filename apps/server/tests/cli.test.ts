// Parity tests for CLI arg parsing (src/cli.ts).
// Expected error strings pin the documented parity surface of the merged CLI.
// The engine-flag grammar mirrors the deleted C++ binary's parse_cli rules:
// same accept/reject shapes, same missing-value and invalid-value wording,
// minus the setr-mcp-server name.

import { describe, expect, test } from "bun:test";

import { parseArgs } from "../src/cli.ts";

describe("parseArgs required/empty", () => {
    test("missing --db throws", () => {
        expect(() => parseArgs([])).toThrow("--db is required");
    });

    test("missing value for --db throws", () => {
        expect(() => parseArgs(["--db"])).toThrow("missing value for --db");
    });

    test("empty --db throws", () => {
        expect(() => parseArgs(["--db", ""])).toThrow("--db requires a non-empty path");
    });

    test("minimal invocation fills defaults", () => {
        expect(parseArgs(["--db", "tree.db"])).toEqual({
            dbPath: "tree.db",
            nodeId: undefined,
            flat: false,
            json: false,
            fullVectors: false,
            topLoss: undefined,
            topFidelity: undefined,
            topFaithfulness: undefined,
            truncate: 60,
            help: false,
            host: false,
            mcp: false,
            inspect: false,
            port: 8123,
            openBrowser: true,
            chat: false,
        });
    });

    test("--help short-circuits before --db validation", () => {
        expect(parseArgs(["--help"]).help).toBe(true);
    });
});

describe("parseArgs numeric values", () => {
    test("--node parses a decimal id", () => {
        expect(parseArgs(["--db", "x", "inspect", "--node", "7"]).nodeId).toBe(7);
    });

    test("--node missing value throws", () => {
        expect(() => parseArgs(["--db", "x", "inspect", "--node"])).toThrow(
            "missing value for --node",
        );
    });

    test.each(["abc", "-1", "+1", "1.5", "0x10", "12 ", ""])(
        "--node rejects %p",
        (value: string) => {
            expect(() => parseArgs(["--db", "x", "inspect", "--node", value])).toThrow(
                `invalid value for --node: ${value}`,
            );
        },
    );

    test("--node accepts up to MAX_SAFE_INTEGER, rejects beyond", () => {
        // JS numbers cannot hold the full u64 id range: cli.ts narrows the
        // C++ parse (which accepts to 2^64-1) at Number.MAX_SAFE_INTEGER.
        expect(parseArgs(["--db", "x", "inspect", "--node", "9007199254740991"]).nodeId).toBe(
            9007199254740991,
        );
        expect(() => parseArgs(["--db", "x", "inspect", "--node", "9007199254740992"])).toThrow(
            "invalid value for --node: 9007199254740992",
        );
        expect(() => parseArgs(["--db", "x", "inspect", "--node", "18446744073709551615"])).toThrow(
            "invalid value for --node: 18446744073709551615",
        );
    });

    test("--top-loss requires n >= 1", () => {
        expect(parseArgs(["--db", "x", "inspect", "--top-loss", "3"]).topLoss).toBe(3);
        expect(() => parseArgs(["--db", "x", "inspect", "--top-loss", "0"])).toThrow(
            "invalid value for --top-loss: 0",
        );
        expect(() => parseArgs(["--db", "x", "inspect", "--top-loss"])).toThrow(
            "missing value for --top-loss",
        );
    });

    test("--top-fidelity/--top-faithfulness parse", () => {
        expect(parseArgs(["--db", "x", "inspect", "--top-fidelity", "2"]).topFidelity).toBe(2);
        expect(parseArgs(["--db", "x", "inspect", "--top-faithfulness", "2"]).topFaithfulness).toBe(
            2,
        );
        expect(() => parseArgs(["--db", "x", "inspect", "--top-fidelity", "0"])).toThrow(
            "invalid value for --top-fidelity: 0",
        );
        expect(() => parseArgs(["--db", "x", "inspect", "--top-faithfulness", "0"])).toThrow(
            "invalid value for --top-faithfulness: 0",
        );
    });

    test("--truncate 0 disables truncation", () => {
        expect(parseArgs(["--db", "x", "inspect", "--truncate", "0"]).truncate).toBe(0);
        expect(() => parseArgs(["--db", "x", "inspect", "--truncate", "-1"])).toThrow(
            "invalid value for --truncate: -1",
        );
    });

    test("--port range is 0-65535", () => {
        expect(parseArgs(["--db", "x", "host", "--port", "65535"]).port).toBe(65535);
        expect(() => parseArgs(["--db", "x", "host", "--port", "65536"])).toThrow(
            "invalid value for --port: 65536 (must be <= 65535)",
        );
    });
});

describe("parseArgs host mode (--open/--no-open)", () => {
    test("host defaults to opening the browser", () => {
        const opts = parseArgs(["--db", "x", "host"]);
        expect(opts.host).toBe(true);
        expect(opts.openBrowser).toBe(true);
    });

    test("--no-open disables the browser in host mode", () => {
        expect(parseArgs(["--db", "x", "host", "--no-open"]).openBrowser).toBe(false);
    });

    test("--open keeps the browser enabled in host mode", () => {
        // --open is a JS-side companion to --no-open (no C++ counterpart);
        // it is host-only like --port/--no-open.
        expect(parseArgs(["--db", "x", "host", "--open"]).openBrowser).toBe(true);
        expect(parseArgs(["--db", "x", "host", "--no-open", "--open"]).openBrowser).toBe(true);
        expect(() => parseArgs(["--db", "x", "--open"])).toThrow(
            "option --open requires host mode",
        );
    });

    test("--port/--no-open require host mode", () => {
        expect(() => parseArgs(["--db", "x", "--port", "8123"])).toThrow(
            "option --port requires host mode",
        );
        expect(() => parseArgs(["--db", "x", "--no-open"])).toThrow(
            "option --no-open requires host mode",
        );
    });

    test.each([
        ["--node", ["--node", "1"]],
        ["--flat", ["--flat"]],
        ["--json", ["--json"]],
        ["--full-vectors", ["--full-vectors"]],
        ["--top-loss", ["--top-loss", "1"]],
        ["--top-fidelity", ["--top-fidelity", "1"]],
        ["--top-faithfulness", ["--top-faithfulness", "1"]],
        ["--truncate", ["--truncate", "60"]],
    ])("host mode rejects %s", (flag: string, extra: string[]) => {
        expect(() => parseArgs(["--db", "x", "host", ...extra])).toThrow(
            `option ${flag} cannot be combined with host mode`,
        );
    });
});

describe("parseArgs combination rules", () => {
    test("--json and --flat are mutually exclusive", () => {
        expect(() => parseArgs(["--db", "x", "inspect", "--json", "--flat"])).toThrow(
            "--json and --flat cannot be combined",
        );
    });

    test("top flags cannot combine with --json/--flat", () => {
        expect(() => parseArgs(["--db", "x", "inspect", "--top-loss", "1", "--json"])).toThrow(
            "--top-loss/--top-fidelity/--top-faithfulness cannot be combined with --json or --flat",
        );
        expect(() =>
            parseArgs(["--db", "x", "inspect", "--top-faithfulness", "1", "--flat"]),
        ).toThrow(
            "--top-loss/--top-fidelity/--top-faithfulness cannot be combined with --json or --flat",
        );
    });

    test("top flags are mutually exclusive", () => {
        expect(() =>
            parseArgs(["--db", "x", "inspect", "--top-loss", "1", "--top-fidelity", "1"]),
        ).toThrow("--top-loss, --top-fidelity and --top-faithfulness are mutually exclusive");
    });

    test("--node excludes --flat and top flags", () => {
        expect(() => parseArgs(["--db", "x", "inspect", "--node", "1", "--flat"])).toThrow(
            "--node cannot be combined with --flat or --top-loss/--top-fidelity/--top-faithfulness",
        );
        expect(() => parseArgs(["--db", "x", "inspect", "--node", "1", "--top-loss", "1"])).toThrow(
            "--node cannot be combined with --flat or --top-loss/--top-fidelity/--top-faithfulness",
        );
    });

    test("--full-vectors requires --json, excludes --node", () => {
        expect(() => parseArgs(["--db", "x", "inspect", "--full-vectors"])).toThrow(
            "--full-vectors requires --json",
        );
        expect(() =>
            parseArgs(["--db", "x", "inspect", "--json", "--full-vectors", "--node", "1"]),
        ).toThrow("--full-vectors cannot be combined with --node");
    });

    test("unknown option/argument throws", () => {
        expect(() => parseArgs(["--db", "x", "inspect", "--bogus"])).toThrow(
            "unknown option: --bogus",
        );
        expect(() => parseArgs(["--db", "x", "inspect", "bogus"])).toThrow(
            "unknown argument: bogus",
        );
    });
});

describe("parseArgs --chat", () => {
    test("--chat with a path parses the config path", () => {
        const opts = parseArgs(["--db", "x", "--chat", "c.json"]);
        expect(opts.chat).toBe(true);
        expect(opts.chatConfigPath).toBe("c.json");
    });

    test("bare --chat enables chat with no config path", () => {
        const opts = parseArgs(["--db", "x", "--chat"]);
        expect(opts.chat).toBe(true);
        expect(opts.chatConfigPath).toBeUndefined();
    });

    test("--chat does not swallow the host positional", () => {
        const opts = parseArgs(["--db", "x", "--chat", "host"]);
        expect(opts.chat).toBe(true);
        expect(opts.host).toBe(true);
        expect(opts.chatConfigPath).toBeUndefined();
    });

    test("--chat does not swallow a following flag", () => {
        expect(() => parseArgs(["--db", "x", "--chat", "--flat"])).toThrow(
            "option --flat cannot be combined with --chat",
        );
    });

    test("--chat empty path throws", () => {
        expect(() => parseArgs(["--db", "x", "--chat", ""])).toThrow(
            "--chat requires a non-empty path",
        );
    });

    test("--chat conflicts with formatting flags (valued form)", () => {
        expect(() => parseArgs(["--db", "x", "--chat", "c.json", "--node", "1"])).toThrow(
            "option --node cannot be combined with --chat",
        );
        expect(() => parseArgs(["--db", "x", "--chat", "c.json", "--flat"])).toThrow(
            "option --flat cannot be combined with --chat",
        );
        expect(() => parseArgs(["--db", "x", "--chat", "c.json", "--json"])).toThrow(
            "option --json cannot be combined with --chat",
        );
        expect(() =>
            parseArgs(["--db", "x", "--chat", "c.json", "--full-vectors", "--json"]),
        ).toThrow("cannot be combined with --chat");
        expect(() => parseArgs(["--db", "x", "--chat", "c.json", "--full-vectors"])).toThrow(
            "option --full-vectors cannot be combined with --chat",
        );
        expect(() => parseArgs(["--db", "x", "--chat", "c.json", "--top-loss", "1"])).toThrow(
            "option --top-loss cannot be combined with --chat",
        );
        expect(() => parseArgs(["--db", "x", "--chat", "c.json", "--top-fidelity", "1"])).toThrow(
            "option --top-fidelity cannot be combined with --chat",
        );
        expect(() =>
            parseArgs(["--db", "x", "--chat", "c.json", "--top-faithfulness", "1"]),
        ).toThrow("option --top-faithfulness cannot be combined with --chat");
        expect(() => parseArgs(["--db", "x", "--chat", "c.json", "--truncate", "60"])).toThrow(
            "option --truncate cannot be combined with --chat",
        );
    });

    test.each([
        ["--node", ["--node", "1"]],
        ["--flat", ["--flat"]],
        ["--json", ["--json"]],
        ["--full-vectors", ["--full-vectors"]],
        ["--top-loss", ["--top-loss", "1"]],
        ["--top-fidelity", ["--top-fidelity", "1"]],
        ["--top-faithfulness", ["--top-faithfulness", "1"]],
        ["--truncate", ["--truncate", "60"]],
    ])("bare --chat rejects %s like the valued form", (flag: string, extra: string[]) => {
        expect(() => parseArgs(["--db", "x", "--chat", ...extra])).toThrow(
            `option ${flag} cannot be combined with --chat`,
        );
    });

    test("--chat with host is allowed", () => {
        expect(parseArgs(["--db", "x", "host", "--chat", "c.json"]).chatConfigPath).toBe("c.json");
    });

    test("chat defaults to false with no config path", () => {
        const opts = parseArgs(["--db", "x"]);
        expect(opts.chat).toBe(false);
        expect(opts.chatConfigPath).toBeUndefined();
    });
});

describe("parseArgs engine flags", () => {
    test("string engine flags parse and carry given-ness", () => {
        const opts = parseArgs([
            "--db",
            "x",
            "--model",
            "m.onnx",
            "--vocab",
            "v.txt",
            "--llm-base-url",
            "http://llm",
            "--llm-model",
            "qwen",
            "--config",
            "engine.json",
        ]);
        expect(opts.modelPath).toBe("m.onnx");
        expect(opts.vocabPath).toBe("v.txt");
        expect(opts.llmBaseUrl).toBe("http://llm");
        expect(opts.llmModel).toBe("qwen");
        expect(opts.configPath).toBe("engine.json");
        // Flag-free runs leave the fields absent.
        expect(parseArgs(["--db", "x"]).llmBaseUrl).toBeUndefined();
    });

    test("--llm-api-key parses and never appears in any error text", () => {
        const opts = parseArgs(["--db", "x", "--llm-api-key", "sk-zzz"]);
        expect(opts.llmApiKey).toBe("sk-zzz");
        expect(() => parseArgs(["--db", "x", "--llm-api-key"])).toThrow(
            "missing value for --llm-api-key",
        );
    });

    test.each([
        ["abc", "invalid value for --beta: abc"],
        ["", "invalid value for --beta: "],
        ["1e999", "invalid value for --beta: 1e999"],
        ["0x10", "invalid value for --beta: 0x10"],
        ["1.5x", "invalid value for --beta: 1.5x"],
    ])("--beta rejects %p", (value, detail) => {
        expect(() => parseArgs(["--db", "x", "--beta", value])).toThrow(detail);
    });

    test("--beta/--tau accept finite decimals incl. signs, and missing values throw", () => {
        expect(parseArgs(["--db", "x", "--beta", "1.25"]).beta).toBe(1.25);
        expect(parseArgs(["--db", "x", "--tau", "-0.5"]).tau).toBe(-0.5);
        expect(parseArgs(["--db", "x", "--tau", ".25"]).tau).toBe(0.25);
        expect(() => parseArgs(["--db", "x", "--beta"])).toThrow("missing value for --beta");
        expect(() => parseArgs(["--db", "x", "--tau"])).toThrow("missing value for --tau");
    });

    test("--llm-timeout is a positive integer capped at LONG_MAX/1000", () => {
        expect(parseArgs(["--db", "x", "--llm-timeout", "600"]).llmTimeoutS).toBe(600);
        // "9223372036854775" (LONG_MAX/1000) parses to the nearest double,
        // 9223372036854776 — the documented >2^53 rounding.
        expect(parseArgs(["--db", "x", "--llm-timeout", "9223372036854775"]).llmTimeoutS).toBe(
            9_223_372_036_854_776,
        );
        expect(() => parseArgs(["--db", "x", "--llm-timeout", "0"])).toThrow(
            "invalid value for --llm-timeout: 0",
        );
        expect(() => parseArgs(["--db", "x", "--llm-timeout", "9223372036854776"])).toThrow(
            "invalid value for --llm-timeout: 9223372036854776",
        );
        expect(() => parseArgs(["--db", "x", "--llm-timeout", "-1"])).toThrow(
            "invalid value for --llm-timeout: -1",
        );
        expect(() => parseArgs(["--db", "x", "--llm-timeout", "1.5"])).toThrow(
            "invalid value for --llm-timeout: 1.5",
        );
    });

    test("--default-budget >= 1, --max-concurrency >= 0, --context-window >= 1", () => {
        expect(parseArgs(["--db", "x", "--default-budget", "4096"]).defaultBudget).toBe(4096);
        expect(() => parseArgs(["--db", "x", "--default-budget", "0"])).toThrow(
            "invalid value for --default-budget: 0",
        );
        expect(parseArgs(["--db", "x", "--max-concurrency", "0"]).maxConcurrency).toBe(0);
        expect(() => parseArgs(["--db", "x", "--max-concurrency", "-1"])).toThrow(
            "invalid value for --max-concurrency: -1",
        );
        expect(parseArgs(["--db", "x", "--context-window", "8192"]).contextWindow).toBe(8192);
        expect(() => parseArgs(["--db", "x", "--context-window", "0"])).toThrow(
            "invalid value for --context-window: 0",
        );
        expect(() => parseArgs(["--db", "x", "--default-budget"])).toThrow(
            "missing value for --default-budget",
        );
        expect(() => parseArgs(["--db", "x", "--max-concurrency"])).toThrow(
            "missing value for --max-concurrency",
        );
        expect(() => parseArgs(["--db", "x", "--context-window"])).toThrow(
            "missing value for --context-window",
        );
    });

    test("--config requires a non-empty path", () => {
        expect(() => parseArgs(["--db", "x", "--config"])).toThrow("missing value for --config");
        expect(() => parseArgs(["--db", "x", "--config", ""])).toThrow(
            "--config requires a non-empty path",
        );
    });

    test("engine flags are allowed in every role (default mcp, inspect, host, chat)", () => {
        expect(parseArgs(["--db", "x", "--beta", "2"]).beta).toBe(2);
        expect(parseArgs(["--db", "x", "inspect", "--beta", "2"]).beta).toBe(2);
        expect(parseArgs(["--db", "x", "host", "--llm-base-url", "u"]).llmBaseUrl).toBe("u");
        expect(parseArgs(["--db", "x", "--chat", "c.json", "--llm-base-url", "u"]).llmBaseUrl).toBe(
            "u",
        );
        expect(parseArgs(["--db", "x", "mcp", "--llm-base-url", "u"]).llmBaseUrl).toBe("u");
    });
});

describe("parseArgs mcp role", () => {
    test("the mcp positional parses the role", () => {
        const opts = parseArgs(["--db", "x", "mcp"]);
        expect(opts.mcp).toBe(true);
        expect(opts.host).toBe(false);
    });

    test("host and mcp are mutually exclusive", () => {
        expect(() => parseArgs(["--db", "x", "host", "mcp"])).toThrow(
            "host and mcp are mutually exclusive",
        );
    });

    test.each([
        ["--chat", ["--chat", "c.json"]],
        ["--node", ["--node", "1"]],
        ["--flat", ["--flat"]],
        ["--json", ["--json"]],
        ["--full-vectors", ["--full-vectors"]],
        ["--top-loss", ["--top-loss", "1"]],
        ["--top-fidelity", ["--top-fidelity", "1"]],
        ["--top-faithfulness", ["--top-faithfulness", "1"]],
        ["--truncate", ["--truncate", "60"]],
    ])("mcp mode rejects %s", (flag, extra) => {
        expect(() => parseArgs(["--db", "x", "mcp", ...extra])).toThrow(
            `option ${flag} cannot be combined with mcp mode`,
        );
    });

    test("mcp mode rejects the host-mode companions via the host-mode rule", () => {
        expect(() => parseArgs(["--db", "x", "mcp", "--port", "8123"])).toThrow(
            "option --port requires host mode",
        );
        expect(() => parseArgs(["--db", "x", "mcp", "--open"])).toThrow(
            "option --open requires host mode",
        );
        expect(() => parseArgs(["--db", "x", "mcp", "--no-open"])).toThrow(
            "option --no-open requires host mode",
        );
    });

    test("--chat does not swallow the mcp positional (the role conflict fires)", () => {
        // If --chat swallowed `mcp` as its config path, this parse would
        // succeed with chatConfigPath "mcp" — the throw proves the positional
        // survived and the role conflict rule rejected the combination.
        expect(() => parseArgs(["--db", "x", "--chat", "mcp"])).toThrow(
            "option --chat cannot be combined with mcp mode",
        );
    });
});

describe("parseArgs inspect role and the default mcp role", () => {
    test("the inspect positional parses the role", () => {
        const opts = parseArgs(["--db", "x", "inspect"]);
        expect(opts.inspect).toBe(true);
        expect(opts.host).toBe(false);
        expect(opts.mcp).toBe(false);
    });

    test("inspect is the only mode accepting the formatting flags", () => {
        const opts = parseArgs(["--db", "x", "inspect", "--flat", "--truncate", "0"]);
        expect(opts.flat).toBe(true);
        expect(opts.truncate).toBe(0);
    });

    test.each([
        ["--node", ["--node", "1"]],
        ["--flat", ["--flat"]],
        ["--json", ["--json"]],
        ["--full-vectors", ["--full-vectors"]],
        ["--top-loss", ["--top-loss", "1"]],
        ["--top-fidelity", ["--top-fidelity", "1"]],
        ["--top-faithfulness", ["--top-faithfulness", "1"]],
        ["--truncate", ["--truncate", "60"]],
    ])(
        "the default role (no positional) rejects %s and names inspect",
        (flag: string, extra: string[]) => {
            expect(() => parseArgs(["--db", "x", ...extra])).toThrow(
                `option ${flag} requires inspect mode`,
            );
        },
    );

    test.each([
        ["host", "host and inspect are mutually exclusive"],
        ["mcp", "mcp and inspect are mutually exclusive"],
    ])("inspect is exclusive with %s regardless of order", (role: string, message: string) => {
        expect(() => parseArgs(["--db", "x", "inspect", role])).toThrow(message);
        expect(() => parseArgs(["--db", "x", role, "inspect"])).toThrow(message);
    });

    test("--chat is exclusive with inspect", () => {
        expect(() => parseArgs(["--db", "x", "--chat", "c.json", "inspect"])).toThrow(
            "option --chat cannot be combined with inspect mode",
        );
    });

    test("--chat does not swallow the inspect positional (the role conflict fires)", () => {
        // If --chat swallowed `inspect` as its config path, this parse would
        // succeed with chatConfigPath "inspect"; the throw proves the
        // positional survived and the exclusivity rule rejected the pair.
        expect(() => parseArgs(["--db", "x", "--chat", "inspect"])).toThrow(
            "option --chat cannot be combined with inspect mode",
        );
    });

    test("--chat stays opt-in at the default role", () => {
        expect(parseArgs(["--db", "x", "--chat", "c.json"]).chatConfigPath).toBe("c.json");
        expect(parseArgs(["--db", "x", "--chat"]).chat).toBe(true);
    });

    test("--port/--open/--no-open still require host mode in inspect mode", () => {
        expect(() => parseArgs(["--db", "x", "inspect", "--port", "8123"])).toThrow(
            "option --port requires host mode",
        );
        expect(() => parseArgs(["--db", "x", "inspect", "--no-open"])).toThrow(
            "option --no-open requires host mode",
        );
    });
});
