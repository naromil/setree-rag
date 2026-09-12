// setr-server entry point (Bun + TypeScript) — the merged app with three
// roles (default = stdio MCP server, `inspect` = one-shot dump, `host` =
// loopback web UI + chat; `mcp` is the explicit default spelling).
// Boot order: cheap CLI/help checks first, then the read-only probe, then the
// store load. Args come from the single cli.ts parser; the host role and the
// one-shot inspector share the boot/format modules.

import { parseArgs, usageText, type Options } from "./cli.ts";
import { checkStoreFile, makeBuildInspection } from "./boot.ts";
import { writeJsonChunks } from "./stdout.ts";
import {
    formatDump,
    formatFlat,
    formatJsonChunks,
    formatNodeText,
    formatTop,
    formatWarnings,
    loadInspection,
    type Inspection,
} from "./inspect.ts";
import { kEmptyStoreMessage, loadTree, openReadonly, type ProbeResult } from "./store.ts";
import { startHostServer } from "./host.ts";
import { loadChatConfig, resolveChatConfigPath } from "./chat/config.ts";
import { createChatHost, createUnconfiguredChatHost, type ChatHostDeps } from "./chat/agent.ts";
import { runChatCli } from "./chat_cli.ts";
import { EngineClient } from "./engine/client.ts";
import { engineCliFromOptions } from "./engine/config.ts";
import { kTools } from "./mcp/registry.ts";
import { McpProtocolServer, serveStdio } from "./mcp/protocol.ts";

function fail(message: string, usage: boolean): never {
    process.stderr.write(`setr-server: ${message}\n`);
    if (usage) {
        process.stderr.write(usageText());
    }
    process.exit(1);
}

async function main(): Promise<void> {
    let opts: Options;
    try {
        opts = parseArgs(process.argv.slice(2));
    } catch (e) {
        fail(e instanceof Error ? e.message : String(e), true);
    }
    if (opts.help) {
        process.stdout.write(usageText());
        return;
    }
    if (opts.host) {
        // serveHost binds the port immediately and throws on failure (address
        // in use, privileged port); report it like every other role instead of
        // letting the throw escape main() as a raw stack trace.
        try {
            serveHost(opts);
        } catch (e) {
            fail(e instanceof Error ? e.message : String(e), false);
        }
        return;
    }
    // The chat REPL is explicit opt-in (--chat); a bare --chat resolves
    // SETR_SERVER_CONFIG, then the default apps/server/chat.config.json, then
    // the interactive setup editor, all inside runChatCli.
    if (opts.chat) {
        try {
            await runChatCli(opts);
        } catch (e) {
            fail(e instanceof Error ? e.message : String(e), false);
        }
        return;
    }
    // `inspect` is the one-shot CLI dumps (the only mode the formatting flags
    // reach).
    if (opts.inspect) {
        await runInspector(opts);
        return;
    }
    // Everything else — the DEFAULT role (no positional) and its explicit
    // spelling `mcp` — is the stdio MCP server (embedded engine). Never
    // returns: exits 0 on EOF, 1 on a fatal engine boot failure.
    await runMcpRole(opts);
}

async function runInspector(opts: Options): Promise<void> {
    let probe: ProbeResult;
    try {
        probe = checkStoreFile(opts.dbPath);
    } catch (e) {
        fail(e instanceof Error ? e.message : String(e), false);
    }

    try {
        const db = openReadonly(opts.dbPath);
        try {
            const tree = loadTree(db);
            const inspection = loadInspection(tree, opts.nodeId, probe.rootRowPresent);
            if (opts.json) {
                await writeJsonChunks(formatJsonChunks(inspection, opts.fullVectors, opts.nodeId));
            } else if (opts.nodeId !== undefined) {
                process.stdout.write(formatNodeText(inspection, opts.nodeId));
                process.stdout.write(formatWarnings(inspection));
            } else if (opts.flat) {
                process.stdout.write(formatFlat(inspection, opts.truncate));
                process.stdout.write(formatWarnings(inspection));
            } else if (opts.topLoss !== undefined) {
                process.stdout.write(formatTop(inspection, "loss", opts.topLoss, opts.truncate));
                process.stdout.write(formatWarnings(inspection));
            } else if (opts.topFidelity !== undefined) {
                process.stdout.write(
                    formatTop(inspection, "fidelity", opts.topFidelity, opts.truncate),
                );
                process.stdout.write(formatWarnings(inspection));
            } else if (opts.topFaithfulness !== undefined) {
                process.stdout.write(
                    formatTop(inspection, "faithfulness", opts.topFaithfulness, opts.truncate),
                );
                process.stdout.write(formatWarnings(inspection));
            } else {
                process.stdout.write(formatDump(inspection, opts.truncate));
                process.stdout.write(formatWarnings(inspection));
            }
        } finally {
            db.close();
        }
    } catch (e) {
        if (e instanceof Error && e.message === kEmptyStoreMessage) {
            process.stdout.write("empty tree\n");
            return;
        }
        fail(`fatal: ${e instanceof Error ? e.message : String(e)}`, false);
    }
}

// The stdio MCP role: builds the engine config from the CLI only (no chat
// config), boots the engine EAGERLY (fail-fast parity with the deleted C++
// binary: a create error is fatal), prints the create warnings, then serves
// the protocol until EOF and exits 0.
async function runMcpRole(opts: Options): Promise<void> {
    const client = new EngineClient(engineCliFromOptions(opts));
    try {
        await client.start();
        await client.create();
    } catch (e) {
        process.stderr.write(`setr-server: fatal: ${e instanceof Error ? e.message : String(e)}\n`);
        process.exit(1);
    }
    const server = new McpProtocolServer(
        // Package version: matches the old SETR_VERSION.
        { name: "setr-server", version: "0.1.0" },
        kTools,
        client.engineRunner,
    );
    await serveStdio(server, { input: Bun.stdin.stream(), output: process.stdout });
    await client.close();
    process.exit(0);
}

/**
 * Serves the tree over loopback HTTP until SIGINT/SIGTERM. The `host` mode in
 * main() is the one entry — host boot lives here, not in a separate serve
 * module.
 * Owns the chat host wiring: ONE EngineClient per process, seeded with the
 * parsed engine CLI options.
 */
function serveHost(opts: Options): void {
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

    const engineCli = engineCliFromOptions(opts);
    const chatPath = resolveChatConfigPath(opts); // undefined only when nothing set AND default file absent
    let chat: ChatHostDeps;
    try {
        // The RESOLVED path is the session's save target: a --chat/SETR_SERVER_CONFIG
        // file is the one the settings form and the REPL keep editing.
        chat =
            chatPath !== undefined
                ? createChatHost(loadChatConfig(chatPath), engineCli, chatPath)
                : createUnconfiguredChatHost(engineCli, chatPath);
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
            console.error("setr-server: warning: failed to open browser");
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

await main();
