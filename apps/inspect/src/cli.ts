// CLI arg parsing for setr-inspect.
// Hand-rolled parser + usage text (no flag libraries); error strings are the
// documented C++-parity surface and stay byte-identical to the original
// setr-inspect binary.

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
    port: number;
    openBrowser: boolean;
    // Chat mode is explicit opt-in: true whenever --chat appears (with or
    // without a config path). chatConfigPath carries the valued form only.
    chat: boolean;
    chatConfigPath?: string;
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

export function usageText(): string {
    return (
        "Usage: setr-inspect --db <path> [host] [options]\n" +
        "\n" +
        "Required:\n" +
        "  --db <path>          SQLite database holding the tree (required, non-empty)\n" +
        "\n" +
        "Options:\n" +
        "  host                 serve the tree over HTTP\n" +
        "  --port <n>           HTTP port for host mode, 0-65535 (default: 8123)\n" +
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
        "                       SETR_INSPECT_CONFIG then apps/inspect/chat.config.json;\n" +
        "                       enables the AI chat REPL — CLI chat is opt-in, flag-free\n" +
        "                       runs inspect one-shot\n" +
        "  --help               show this usage text\n" +
        "\n" +
        "Rules:\n" +
        "  --json and --flat are mutually exclusive; both are exclusive with\n" +
        "  --top-loss/--top-fidelity/--top-faithfulness, and the three top\n" +
        "  flags are mutually exclusive.\n" +
        "  --node is exclusive with --flat and --top-loss/--top-fidelity/\n" +
        "  --top-faithfulness.\n" +
        "  --full-vectors requires --json and is exclusive with --node.\n" +
        "  host mode is exclusive with --node/--flat/--json/--full-vectors/\n" +
        "  --top-loss/--top-fidelity/--top-faithfulness/--truncate.\n" +
        "  --chat is exclusive with --node/--flat/--json/--full-vectors/\n" +
        "  --top-loss/--top-fidelity/--top-faithfulness/--truncate.\n"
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
        } else if (arg === "--chat") {
            opts.chat = true;
            // --chat takes an OPTIONAL value (deliberate deviation from the
            // C++-parity surface: the `missing value for --chat` error is
            // removed). The next token is the config path only when it looks
            // like one — exists, does not start with `-`, and is not the
            // `host` positional (so `--chat host` is host mode + bare chat,
            // and `--chat --flat` is a bare --chat that hits the conflict
            // rule below). The empty-string value keeps its pinned error.
            const next = i + 1 < argv.length ? argv[i + 1] : undefined;
            if (next !== undefined && !next.startsWith("-") && next !== "host") {
                i++;
                if (next === "") throw new Error("--chat requires a non-empty path");
                opts.chatConfigPath = next;
            }
        } else if (arg.startsWith("-")) {
            throw new Error(`unknown option: ${arg}`);
        } else {
            throw new Error(`unknown argument: ${arg}`);
        }
    }
    if (opts.dbPath === "") {
        throw new Error("--db is required");
    }

    if (opts.host) {
        let offending: string | null = null;
        if (opts.nodeId !== undefined) {
            offending = "--node";
        } else if (opts.flat) {
            offending = "--flat";
        } else if (opts.json) {
            offending = "--json";
        } else if (opts.fullVectors) {
            offending = "--full-vectors";
        } else if (opts.topLoss !== undefined) {
            offending = "--top-loss";
        } else if (opts.topFidelity !== undefined) {
            offending = "--top-fidelity";
        } else if (opts.topFaithfulness !== undefined) {
            offending = "--top-faithfulness";
        } else if (truncateExplicit) {
            offending = "--truncate";
        }
        if (offending !== null) {
            throw new Error(`option ${offending} cannot be combined with host mode`);
        }
    }
    // Conflict rules key on the chat FLAG (not chatConfigPath): the valued
    // and bare forms of --chat are rejected identically.
    if (opts.chat) {
        let chatOffending: string | null = null;
        if (opts.nodeId !== undefined) chatOffending = "--node";
        else if (opts.flat) chatOffending = "--flat";
        else if (opts.json) chatOffending = "--json";
        else if (opts.fullVectors) chatOffending = "--full-vectors";
        else if (opts.topLoss !== undefined) chatOffending = "--top-loss";
        else if (opts.topFidelity !== undefined) chatOffending = "--top-fidelity";
        else if (opts.topFaithfulness !== undefined) chatOffending = "--top-faithfulness";
        else if (truncateExplicit) chatOffending = "--truncate";
        if (chatOffending !== null)
            throw new Error(`option ${chatOffending} cannot be combined with --chat`);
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
