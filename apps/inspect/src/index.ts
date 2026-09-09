// setr-inspect entry point (Bun + TypeScript).
// Boot order: cheap CLI/help checks first, then the read-only probe, then the
// store load. Args come from the single cli.ts parser; host mode delegates
// serving to serveHost in serve.ts, so both entries share one boot path.

import { parseArgs, usageText, type Options } from "./cli.ts";
import { checkStoreFile } from "./boot.ts";
import {
    formatDump,
    formatFlat,
    formatJson,
    formatNodeText,
    formatTop,
    formatWarnings,
    loadInspection,
} from "./inspect.ts";
import { kEmptyStoreMessage, loadTree, openReadonly, type ProbeResult } from "./store.ts";
import { serveHost } from "./serve.ts";
import { runChatCli } from "./chat_cli.ts";

function fail(message: string, usage: boolean): never {
    process.stderr.write(`setr-inspect: ${message}\n`);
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
        serveHost(opts);
        return;
    }
    // The chat REPL is explicit opt-in (--chat); every other non-host run —
    // including flag-free ones at the default truncation — is the one-shot
    // inspector. A bare --chat resolves SETR_INSPECT_CONFIG, then the
    // default apps/inspect/chat.config.json, then the interactive setup
    // editor, all inside runChatCli.
    if (opts.chat) {
        try {
            await runChatCli(opts);
        } catch (e) {
            fail(e instanceof Error ? e.message : String(e), false);
        }
        return;
    }
    await runInspector(opts);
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
                process.stdout.write(formatJson(inspection, opts.fullVectors, opts.nodeId));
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

await main();
