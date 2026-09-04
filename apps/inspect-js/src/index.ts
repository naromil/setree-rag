// setr-inspect-js entry point (Bun + TypeScript).
// Mirrors apps/inspect/inspect.hpp Options + `host` subcommand shape:
//   bun run src/index.ts --db <path> [--node <id>] [--flat] [--json]
//   bun run src/index.ts --db <path> host [--port 8123]
// Currently a CLI skeleton: the SQLite read (bun:sqlite, readonly) and the
// loopback host (Bun.serve, 127.0.0.1 only) land here next.

type Options = {
    dbPath: string;
    nodeId?: number;
    flat: boolean;
    json: boolean;
    host: boolean;
    port: number;
};

function usage(): string {
    return [
        "setr-inspect-js --db <path> [--node <id>] [--flat] [--json]",
        "setr-inspect-js --db <path> host [--port 8123]",
    ].join("\n");
}

function parseArgs(argv: string[]): Options {
    const opts: Options = { dbPath: "", flat: false, json: false, host: false, port: 8123 };
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i]!;
        if (arg === "--db" && i + 1 < argv.length) opts.dbPath = argv[++i]!;
        else if (arg === "--node" && i + 1 < argv.length) opts.nodeId = Number(argv[++i]);
        else if (arg === "--flat") opts.flat = true;
        else if (arg === "--json") opts.json = true;
        else if (arg === "host") opts.host = true;
        else if (arg === "--port" && i + 1 < argv.length) opts.port = Number(argv[++i]);
        else if (arg === "--help" || arg === "-h") {
            console.log(usage());
            process.exit(0);
        }
    }
    return opts;
}

const opts = parseArgs(Bun.argv.slice(2));
if (!opts.dbPath) {
    console.error("missing --db <path>\n" + usage());
    process.exit(2);
}

console.log(
    opts.host
        ? `host mode (stub): db=${opts.dbPath} port=${opts.port}`
        : `inspect mode (stub): db=${opts.dbPath} node=${opts.nodeId ?? "all"}`,
);
