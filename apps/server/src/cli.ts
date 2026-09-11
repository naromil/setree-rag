// CLI arg parsing for setr-server.
// Hand-rolled parser + usage text (no flag libraries); error strings are the
// documented parity surface of the merged CLI. The engine-flag grammar
// (numeric shapes, bounds, missing-value rules) mirrors the deleted C++
// binary's parse_cli (apps/mcp-server/main.cpp, deleted in the merge —
// ADR-0026) — same accept/reject behavior, same wording minus the
// setr-mcp-server name.

export interface Options {
    dbPath: string;
    nodeId?: number;
    flat: boolean;
    json: boolean;
    fullVectors: boolean;
    topLoss?: number;
    topFidelity?: number;
    topFaithfulness?: number;
    truncate: number;
    help: boolean;
    host: boolean;
    mcp: boolean;
    // The `inspect` positional selects the one-shot dumps (the only mode that
    // accepts the formatting-flag family). Absent role positional = the
    // default stdio MCP role, which is what `mcp` spells explicitly.
    inspect: boolean;
    port: number;
    openBrowser: boolean;
    // Chat mode is explicit opt-in: true whenever --chat appears (with or
    // without a config path). chatConfigPath carries the valued form only.
    chat: boolean;
    chatConfigPath?: string;
    // Engine options (the merged app's engine surface). Accepted in every
    // role, only meaningful where the engine boots (host chat, --chat, mcp);
    // each field is present only when its flag was given.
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
    configPath?: string;
}

// Decimal size parser mirroring the C++ parse_size helper (base-10,
// strtoull-style: leading ASCII whitespace skipped, no sign allowed, overflow
// past 2^64-1 rejected, below min rejected). Values past
// Number.MAX_SAFE_INTEGER are rejected as well: JS doubles cannot carry them
// exactly (the host.ts parseUint guard does the same).
const kU64Max = (1n << 64n) - 1n;

function parseSize(text: string, minValue: number): number | null {
    if (!/^[ \t\n\v\f\r]*[0-9]+$/.test(text)) {
        return null;
    }
    let value: bigint;
    try {
        value = BigInt(text.trim());
    } catch {
        return null;
    }
    if (value < BigInt(minValue) || value > kU64Max) {
        return null;
    }
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
        return null;
    }
    return Number(value);
}

// Decimal float parser mirroring the C++ parse_float helper (strtof-shaped:
// optional sign, decimal grammar, full parse, finite value). Hex floats are
// rejected on purpose — the value rides JSON to the engine, where only
// decimal doubles exist.
function parseFloatFinite(text: string): number | null {
    if (!/^[ \t\n\v\f\r]*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/.test(text)) {
        return null;
    }
    const value = Number(text);
    return Number.isFinite(value) ? value : null;
}

// Positive whole-second count for --llm-timeout, mirroring the C++ parse
// positive_long rules: no sign, decimal digits only, and the out-of-range cap
// is LONG_MAX / 1000 (the largest second-count whose millisecond product fits
// in a signed long).
// LONG_MAX / 1000 as an exact bigint (the double 9_223_372_036_854_775 would
// round up to ...776 and admit one value past the C++ cap).
const kLlmTimeoutMax = 9_223_372_036_854_775n;

function parseLlmTimeout(text: string): number | null {
    if (!/^[0-9]+$/.test(text)) {
        return null;
    }
    let value: bigint;
    try {
        value = BigInt(text);
    } catch {
        return null;
    }
    if (value < 1n || value > kLlmTimeoutMax) {
        return null;
    }
    // Values above 2^53 round on conversion — the documented JSON divergence.
    return Number(value);
}

// The formatting-flag family every role mode (host, --chat, mcp) rejects and
// the default MCP role redirects to inspect — one scan shared by the conflict
// rules so their flag lists cannot drift apart. Returns the first offending
// flag in the fixed precedence order, or null when the option set carries
// none.
function formattingFlagOffense(opts: Options, truncateExplicit: boolean): string | null {
    if (opts.nodeId !== undefined) return "--node";
    if (opts.flat) return "--flat";
    if (opts.json) return "--json";
    if (opts.fullVectors) return "--full-vectors";
    if (opts.topLoss !== undefined) return "--top-loss";
    if (opts.topFidelity !== undefined) return "--top-fidelity";
    if (opts.topFaithfulness !== undefined) return "--top-faithfulness";
    if (truncateExplicit) return "--truncate";
    return null;
}

export function usageText(): string {
    return (
        "Usage: setr-server --db <path> [inspect|host|mcp] [options]\n" +
        "\n" +
        "Required:\n" +
        "  --db <path>          SQLite database holding the tree (required, non-empty)\n" +
        "\n" +
        "Roles (positional; without one the stdio MCP server runs):\n" +
        "  inspect              one-shot CLI dumps (the ONLY mode accepting the\n" +
        "                       formatting options below)\n" +
        "  host                 serve the tree over HTTP\n" +
        "  mcp                  run the stdio MCP server (embedded engine) — the\n" +
        "                       explicit spelling of the default role\n" +
        "\n" +
        "Options:\n" +
        "  --port <n>           HTTP port for host mode, 0-65535 (default: 8123)\n" +
        "  --open               explicitly open the browser in host mode (same as the\n" +
        "                       default)\n" +
        "  --no-open            do not auto-open a browser in host mode\n" +
        "  --node <id>          inspect a single node by id\n" +
        "  --flat               flat listing of all nodes\n" +
        "  --json               JSON output\n" +
        "  --full-vectors       include full embedding vectors (requires --json)\n" +
        "  --top-loss <n>       top-n nodes by loss, n >= 1\n" +
        "  --top-fidelity <n>   top-n nodes by fidelity, n >= 1\n" +
        "  --top-faithfulness <n> top-n nodes by lowest faithfulness, n >= 1\n" +
        "  --truncate <n>       truncate node text to n characters (default: 60)\n" +
        "  --chat [path]        chat mode config JSON; without a path uses\n" +
        "                       SETR_SERVER_CONFIG then apps/server/chat.config.json;\n" +
        "                       enables the AI chat REPL — CLI chat is opt-in; a run\n" +
        "                       without `--chat` and without a role positional is\n" +
        "                       the stdio MCP server\n" +
        "  --model <path>       ONNX embedding model (default: env\n" +
        "                       SETR_ALL_MINILM_MODEL_PATH or the vendored asset)\n" +
        "  --vocab <path>       tokenizer vocab (default: env\n" +
        "                       SETR_ALL_MINILM_VOCAB_PATH or the vendored asset)\n" +
        "  --llm-base-url <url> OpenAI-compatible chat-completions base URL; enables\n" +
        "                       (trigger_maintain, build)\n" +
        "  --llm-model <name>   model name sent to the LLM endpoint (default: endpoint\n" +
        "                       default)\n" +
        "  --llm-api-key <key>  explicit API key override, for non-shell\n" +
        "                       environments only (default: env SETR_LLM_API_KEY;\n" +
        "                       never echoed in usage or errors)\n" +
        "  --llm-timeout <s>    whole-request wall-clock transport bound, seconds\n" +
        "                       (default: 600; 0/negative/non-numeric is an error)\n" +
        "  --beta <float>       capability beta (default: 1.0)\n" +
        "  --tau <float>        capability tau per-child threshold (default: off =\n" +
        "                       budget-only)\n" +
        "  --default-budget <n> retrieve token budget when the tool omits it\n" +
        "                       (default: 4096, must be >= 1)\n" +
        "  --max-concurrency <n>\n" +
        "                       build-tree LLM in-flight calls per level (default: 0 =\n" +
        "                       auto = up to 256; 1 = serial; >= 2 = explicit cap)\n" +
        "  --context-window <n> Target LLM input context-window size in tokens\n" +
        "                       (default: unbounded = no input truncation)\n" +
        "  --config <path>      startup config JSON (default: env SETR_CONFIG; built-in\n" +
        "                       defaults when neither is given)\n" +
        "  --help               show this usage text\n" +
        "\n" +
        "Rules:\n" +
        "  The formatting options (--node/--flat/--json/--full-vectors/\n" +
        "  --top-loss/--top-fidelity/--top-faithfulness/--truncate) are\n" +
        "  inspect-only: with no role positional they fail as `option <flag>\n" +
        "  requires inspect mode`, and `mcp` fails as `option <flag> cannot be\n" +
        "  combined with mcp mode`.\n" +
        "  --json and --flat are mutually exclusive; both are exclusive with\n" +
        "  --top-loss/--top-fidelity/--top-faithfulness, and the three top\n" +
        "  flags are mutually exclusive.\n" +
        "  --node is exclusive with --flat and --top-loss/--top-fidelity/\n" +
        "  --top-faithfulness.\n" +
        "  --full-vectors requires --json and is exclusive with --node.\n" +
        "  inspect is exclusive with host and mcp, and --chat is exclusive\n" +
        "  with inspect.\n" +
        "  host mode is exclusive with --node/--flat/--json/--full-vectors/\n" +
        "  --top-loss/--top-fidelity/--top-faithfulness/--truncate.\n" +
        "  --chat is exclusive with --node/--flat/--json/--full-vectors/\n" +
        "  --top-loss/--top-fidelity/--top-faithfulness/--truncate.\n" +
        "  mcp mode is exclusive with --chat, the formatting flags above, and\n" +
        "  --port/--open/--no-open; host and mcp are mutually exclusive.\n" +
        "  host and --chat combine into host mode with chat enabled.\n" +
        "  --port/--open/--no-open require host mode.\n"
    );
}

export function parseArgs(argv: string[]): Options {
    const opts: Options = {
        dbPath: "",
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
    };
    // --truncate has a non-zero default, so explicitness (not the value) is
    // what host-mode rejection must see; same for the host-only
    // --port/--open/--no-open.
    let truncateExplicit = false;
    let portExplicit = false;
    let openExplicit = false;
    let noOpenExplicit = false;
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i]!;
        if (arg === "--help") {
            opts.help = true;
            return opts;
        }
        const valueOf = (): string | null => {
            if (i + 1 >= argv.length) {
                return null;
            }
            i++;
            return argv[i]!;
        };
        if (arg === "--db") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --db");
            }
            if (value === "") {
                throw new Error("--db requires a non-empty path");
            }
            opts.dbPath = value;
        } else if (arg === "--node") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --node");
            }
            const nodeId = parseSize(value, 0);
            if (nodeId === null) {
                throw new Error(`invalid value for --node: ${value}`);
            }
            opts.nodeId = nodeId;
        } else if (arg === "--flat") {
            opts.flat = true;
        } else if (arg === "--json") {
            opts.json = true;
        } else if (arg === "--full-vectors") {
            opts.fullVectors = true;
        } else if (arg === "--top-loss") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --top-loss");
            }
            const count = parseSize(value, 1);
            if (count === null) {
                throw new Error(`invalid value for --top-loss: ${value}`);
            }
            opts.topLoss = count;
        } else if (arg === "--top-fidelity") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --top-fidelity");
            }
            const count = parseSize(value, 1);
            if (count === null) {
                throw new Error(`invalid value for --top-fidelity: ${value}`);
            }
            opts.topFidelity = count;
        } else if (arg === "--top-faithfulness") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --top-faithfulness");
            }
            const count = parseSize(value, 1);
            if (count === null) {
                throw new Error(`invalid value for --top-faithfulness: ${value}`);
            }
            opts.topFaithfulness = count;
        } else if (arg === "--truncate") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --truncate");
            }
            const count = parseSize(value, 0);
            if (count === null) {
                throw new Error(`invalid value for --truncate: ${value}`);
            }
            opts.truncate = count;
            truncateExplicit = true;
        } else if (arg === "--port") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --port");
            }
            const port = parseSize(value, 0);
            if (port === null) {
                throw new Error(`invalid value for --port: ${value}`);
            }
            if (port > 65535) {
                throw new Error(`invalid value for --port: ${value} (must be <= 65535)`);
            }
            opts.port = port;
            portExplicit = true;
        } else if (arg === "--open") {
            opts.openBrowser = true;
            openExplicit = true;
        } else if (arg === "--no-open") {
            opts.openBrowser = false;
            noOpenExplicit = true;
        } else if (arg === "host") {
            opts.host = true;
        } else if (arg === "mcp") {
            opts.mcp = true;
        } else if (arg === "inspect") {
            opts.inspect = true;
        } else if (arg === "--chat") {
            opts.chat = true;
            // --chat takes an OPTIONAL value (deliberate deviation from the
            // C++-parity surface: the `missing value for --chat` error is
            // removed). The next token is the config path only when it looks
            // like one — exists, does not start with `-`, and is not one of
            // the role positionals (so `--chat host` is host mode + bare chat,
            // `--chat inspect` is inspect mode + the conflict error, and
            // `--chat --flat` is a bare --chat that hits the conflict rule
            // below). The empty-string value keeps its pinned error.
            const next = i + 1 < argv.length ? argv[i + 1] : undefined;
            if (
                next !== undefined &&
                !next.startsWith("-") &&
                next !== "host" &&
                next !== "mcp" &&
                next !== "inspect"
            ) {
                i++;
                if (next === "") throw new Error("--chat requires a non-empty path");
                opts.chatConfigPath = next;
            }
        } else if (arg === "--model") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --model");
            }
            opts.modelPath = value;
        } else if (arg === "--vocab") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --vocab");
            }
            opts.vocabPath = value;
        } else if (arg === "--llm-base-url") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --llm-base-url");
            }
            opts.llmBaseUrl = value;
        } else if (arg === "--llm-model") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --llm-model");
            }
            opts.llmModel = value;
        } else if (arg === "--llm-api-key") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --llm-api-key");
            }
            // Never echoed anywhere: parse errors and usage text do not embed
            // flag values, and this key is never rendered.
            opts.llmApiKey = value;
        } else if (arg === "--llm-timeout") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --llm-timeout");
            }
            const seconds = parseLlmTimeout(value);
            if (seconds === null) {
                throw new Error(`invalid value for --llm-timeout: ${value}`);
            }
            opts.llmTimeoutS = seconds;
        } else if (arg === "--beta") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --beta");
            }
            const beta = parseFloatFinite(value);
            if (beta === null) {
                throw new Error(`invalid value for --beta: ${value}`);
            }
            opts.beta = beta;
        } else if (arg === "--tau") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --tau");
            }
            const tau = parseFloatFinite(value);
            if (tau === null) {
                throw new Error(`invalid value for --tau: ${value}`);
            }
            opts.tau = tau;
        } else if (arg === "--default-budget") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --default-budget");
            }
            const budget = parseSize(value, 1);
            if (budget === null) {
                throw new Error(`invalid value for --default-budget: ${value}`);
            }
            opts.defaultBudget = budget;
        } else if (arg === "--max-concurrency") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --max-concurrency");
            }
            const concurrency = parseSize(value, 0);
            if (concurrency === null) {
                throw new Error(`invalid value for --max-concurrency: ${value}`);
            }
            opts.maxConcurrency = concurrency;
        } else if (arg === "--context-window") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --context-window");
            }
            const window = parseSize(value, 1);
            if (window === null) {
                throw new Error(`invalid value for --context-window: ${value}`);
            }
            opts.contextWindow = window;
        } else if (arg === "--config") {
            const value = valueOf();
            if (value === null) {
                throw new Error("missing value for --config");
            }
            if (value === "") {
                throw new Error("--config requires a non-empty path");
            }
            opts.configPath = value;
        } else if (arg.startsWith("-")) {
            throw new Error(`unknown option: ${arg}`);
        } else {
            throw new Error(`unknown argument: ${arg}`);
        }
    }
    if (opts.dbPath === "") {
        throw new Error("--db is required");
    }

    // inspect is the only mode that reads the formatting-flag family, and it
    // is a role like host/mcp: it never combines with another role, and chat
    // stays host/CLI-only.
    if (opts.inspect) {
        if (opts.host) {
            throw new Error("host and inspect are mutually exclusive");
        }
        if (opts.mcp) {
            throw new Error("mcp and inspect are mutually exclusive");
        }
        if (opts.chat) {
            throw new Error("option --chat cannot be combined with inspect mode");
        }
    }
    if (opts.host) {
        const offending = formattingFlagOffense(opts, truncateExplicit);
        if (offending !== null) {
            throw new Error(`option ${offending} cannot be combined with host mode`);
        }
    }
    // Conflict rules key on the chat FLAG (not chatConfigPath): the valued
    // and bare forms of --chat are rejected identically.
    if (opts.chat) {
        const chatOffending = formattingFlagOffense(opts, truncateExplicit);
        if (chatOffending !== null) {
            throw new Error(`option ${chatOffending} cannot be combined with --chat`);
        }
    }
    // mcp mode is a role like host: no formatting flags, no --chat, and no
    // host-mode companions (--port/--open/--no-open already require host mode
    // below). Engine options are allowed and meaningful here.
    if (opts.mcp) {
        if (opts.host) {
            throw new Error("host and mcp are mutually exclusive");
        }
        if (opts.chat) {
            throw new Error("option --chat cannot be combined with mcp mode");
        }
        const mcpOffending = formattingFlagOffense(opts, truncateExplicit);
        if (mcpOffending !== null) {
            throw new Error(`option ${mcpOffending} cannot be combined with mcp mode`);
        }
    }
    // No role positional → the DEFAULT stdio MCP role. It rejects the
    // formatting flags like an explicit `mcp` does, but the wording names the
    // fix because the role is implicit (and --chat keeps its own rule above).
    if (!opts.inspect && !opts.host && !opts.mcp && !opts.chat) {
        const defaultOffending = formattingFlagOffense(opts, truncateExplicit);
        if (defaultOffending !== null) {
            throw new Error(`option ${defaultOffending} requires inspect mode`);
        }
    }
    if (!opts.host && portExplicit) {
        throw new Error("option --port requires host mode");
    }
    if (!opts.host && openExplicit) {
        throw new Error("option --open requires host mode");
    }
    if (!opts.host && noOpenExplicit) {
        throw new Error("option --no-open requires host mode");
    }

    if (opts.json && opts.flat) {
        throw new Error("--json and --flat cannot be combined");
    }
    const wantsTop =
        opts.topLoss !== undefined ||
        opts.topFidelity !== undefined ||
        opts.topFaithfulness !== undefined;
    if (wantsTop && (opts.json || opts.flat)) {
        throw new Error(
            "--top-loss/--top-fidelity/--top-faithfulness cannot be combined with --json or --flat",
        );
    }
    const topCount =
        (opts.topLoss !== undefined ? 1 : 0) +
        (opts.topFidelity !== undefined ? 1 : 0) +
        (opts.topFaithfulness !== undefined ? 1 : 0);
    if (topCount > 1) {
        throw new Error("--top-loss, --top-fidelity and --top-faithfulness are mutually exclusive");
    }
    if (opts.nodeId !== undefined && (opts.flat || wantsTop)) {
        throw new Error(
            "--node cannot be combined with --flat or --top-loss/--top-fidelity/--top-faithfulness",
        );
    }
    if (opts.fullVectors && !opts.json) {
        throw new Error("--full-vectors requires --json");
    }
    if (opts.fullVectors && opts.nodeId !== undefined) {
        throw new Error("--full-vectors cannot be combined with --node");
    }

    return opts;
}
