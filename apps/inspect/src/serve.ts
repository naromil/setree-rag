// Host-mode entry for setr-inspect:
//
//   bun run src/serve.ts --db <path> [--port 8123] [--open] [--no-open]
//
// Boot order: cheap CLI checks first, then existence, then the read-only
// probe, then the store read — any failure is loud (exit 1).
// Serves the UI on 127.0.0.1 until SIGINT/SIGTERM.
//
// Args are parsed by the single cli.ts parser shared with src/index.ts, so
// flag semantics converge: --open is accepted explicitly (same effect as the
// default auto-open), bare --db/--port report a missing value, and errors
// carry the `setr-inspect: ` prefix with the documented error text.
//
// Browser behavior: the system browser opens to the served URL by default
// (xdg-open on Linux, open on macOS, start via cmd on
// Windows); --no-open opts out, --open is accepted explicitly (same effect
// as the default). A failed open never fails the server — one stderr line,
// then keep serving.

import { startHostServer } from "./host.ts";
import { checkStoreFile, makeBuildInspection } from "./boot.ts";
import { parseArgs, usageText, type Options } from "./cli.ts";
import { type Inspection } from "./inspect.ts";
import { type ProbeResult } from "./store.ts";
import { loadChatConfig, resolveChatConfigPath } from "./chat/config.ts";
import { createChatHost, createUnconfiguredChatHost, type ChatHostDeps } from "./chat/agent.ts";

function fail(message: string, usage: boolean): never {
    process.stderr.write(`setr-inspect: ${message}\n`);
    if (usage) {
        process.stderr.write(usageText());
    }
    process.exit(1);
}

/**
 * Serves the tree over loopback HTTP until SIGINT/SIGTERM. Owns the whole
 * host path for both entries: `bun run src/serve.ts` and the `host` mode in
 * src/index.ts converge here, so the stub-free serving behavior cannot drift.
 */
export function serveHost(opts: Options): void {
    let probe: ProbeResult;
    try {
        probe = checkStoreFile(opts.dbPath);
    } catch (e) {
        fail(e instanceof Error ? e.message : String(e), false);
    }
    // Builds the Inspection snapshot from the store; boot and POST
    // /api/reload share this single closure so their semantics are
    // identical.
    const buildInspection = makeBuildInspection(opts.dbPath, probe.rootRowPresent);

    let initial: Inspection;
    try {
        initial = buildInspection();
    } catch (e) {
        fail(`fatal: ${e instanceof Error ? e.message : String(e)}`, false);
    }

    const chatPath = resolveChatConfigPath(opts); // undefined only when nothing set AND default file absent
    let chat: ChatHostDeps;
    try {
        chat =
            chatPath !== undefined
                ? createChatHost(loadChatConfig(chatPath))
                : createUnconfiguredChatHost();
    } catch (e) {
        fail(e instanceof Error ? e.message : String(e), false);
    }
    const server = startHostServer(initial, { port: opts.port }, buildInspection, undefined, chat);

    console.log(`Serving on ${server.url}`);
    console.log("press Ctrl-C to stop");

    if (opts.openBrowser) {
        try {
            let opener: string[];
            if (process.platform === "darwin") opener = ["open", server.url];
            else if (process.platform === "win32") opener = ["cmd", "/c", "start", "", server.url];
            else opener = ["xdg-open", server.url];
            const proc = Bun.spawn(opener, { stdin: "ignore", stdout: "ignore", stderr: "ignore" });
            proc.unref();
        } catch {
            console.error("setr-inspect: warning: failed to open browser");
        }
    }

    let stopping = false;
    async function shutdown(): Promise<void> {
        if (stopping) return;
        stopping = true;
        server.stop();
        await chat.close();
        console.log("stopped");
        process.exit(0);
    }
    process.on("SIGINT", shutdown);
    process.on("SIGTERM", shutdown);
}

function main(argv: string[]): void {
    let opts: Options;
    try {
        // Always host mode here; a stray `host` token keeps C++-shaped
        // `... --db <path> host` invocations working.
        opts = parseArgs(["host", ...argv]);
    } catch (e) {
        fail(e instanceof Error ? e.message : String(e), true);
    }
    if (opts.help) {
        process.stdout.write(usageText());
        return;
    }
    serveHost(opts);
}

if (import.meta.main) {
    main(Bun.argv.slice(2));
}
