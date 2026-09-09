// Parity tests for CLI arg parsing (src/cli.ts).
// Expected error strings pin the documented C++-parity surface of the CLI:
// every message below is byte-identical to the original setr-inspect binary.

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
        expect(parseArgs(["--db", "x", "--node", "7"]).nodeId).toBe(7);
    });

    test("--node missing value throws", () => {
        expect(() => parseArgs(["--db", "x", "--node"])).toThrow("missing value for --node");
    });

    test.each(["abc", "-1", "+1", "1.5", "0x10", "12 ", ""])(
        "--node rejects %p",
        (value: string) => {
            expect(() => parseArgs(["--db", "x", "--node", value])).toThrow(
                `invalid value for --node: ${value}`,
            );
        },
    );

    test("--node accepts up to MAX_SAFE_INTEGER, rejects beyond", () => {
        // JS numbers cannot hold the full u64 id range: cli.ts narrows the
        // C++ parse (which accepts to 2^64-1) at Number.MAX_SAFE_INTEGER.
        expect(parseArgs(["--db", "x", "--node", "9007199254740991"]).nodeId).toBe(
            9007199254740991,
        );
        expect(() => parseArgs(["--db", "x", "--node", "9007199254740992"])).toThrow(
            "invalid value for --node: 9007199254740992",
        );
        expect(() => parseArgs(["--db", "x", "--node", "18446744073709551615"])).toThrow(
            "invalid value for --node: 18446744073709551615",
        );
    });

    test("--top-loss requires n >= 1", () => {
        expect(parseArgs(["--db", "x", "--top-loss", "3"]).topLoss).toBe(3);
        expect(() => parseArgs(["--db", "x", "--top-loss", "0"])).toThrow(
            "invalid value for --top-loss: 0",
        );
        expect(() => parseArgs(["--db", "x", "--top-loss"])).toThrow(
            "missing value for --top-loss",
        );
    });

    test("--top-fidelity/--top-faithfulness parse", () => {
        expect(parseArgs(["--db", "x", "--top-fidelity", "2"]).topFidelity).toBe(2);
        expect(parseArgs(["--db", "x", "--top-faithfulness", "2"]).topFaithfulness).toBe(2);
        expect(() => parseArgs(["--db", "x", "--top-fidelity", "0"])).toThrow(
            "invalid value for --top-fidelity: 0",
        );
        expect(() => parseArgs(["--db", "x", "--top-faithfulness", "0"])).toThrow(
            "invalid value for --top-faithfulness: 0",
        );
    });

    test("--truncate 0 disables truncation", () => {
        expect(parseArgs(["--db", "x", "--truncate", "0"]).truncate).toBe(0);
        expect(() => parseArgs(["--db", "x", "--truncate", "-1"])).toThrow(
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
        expect(() => parseArgs(["--db", "x", "--json", "--flat"])).toThrow(
            "--json and --flat cannot be combined",
        );
    });

    test("top flags cannot combine with --json/--flat", () => {
        expect(() => parseArgs(["--db", "x", "--top-loss", "1", "--json"])).toThrow(
            "--top-loss/--top-fidelity/--top-faithfulness cannot be combined with --json or --flat",
        );
        expect(() => parseArgs(["--db", "x", "--top-faithfulness", "1", "--flat"])).toThrow(
            "--top-loss/--top-fidelity/--top-faithfulness cannot be combined with --json or --flat",
        );
    });

    test("top flags are mutually exclusive", () => {
        expect(() => parseArgs(["--db", "x", "--top-loss", "1", "--top-fidelity", "1"])).toThrow(
            "--top-loss, --top-fidelity and --top-faithfulness are mutually exclusive",
        );
    });

    test("--node excludes --flat and top flags", () => {
        expect(() => parseArgs(["--db", "x", "--node", "1", "--flat"])).toThrow(
            "--node cannot be combined with --flat or --top-loss/--top-fidelity/--top-faithfulness",
        );
        expect(() => parseArgs(["--db", "x", "--node", "1", "--top-loss", "1"])).toThrow(
            "--node cannot be combined with --flat or --top-loss/--top-fidelity/--top-faithfulness",
        );
    });

    test("--full-vectors requires --json, excludes --node", () => {
        expect(() => parseArgs(["--db", "x", "--full-vectors"])).toThrow(
            "--full-vectors requires --json",
        );
        expect(() => parseArgs(["--db", "x", "--json", "--full-vectors", "--node", "1"])).toThrow(
            "--full-vectors cannot be combined with --node",
        );
    });

    test("unknown option/argument throws", () => {
        expect(() => parseArgs(["--db", "x", "--bogus"])).toThrow("unknown option: --bogus");
        expect(() => parseArgs(["--db", "x", "bogus"])).toThrow("unknown argument: bogus");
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
