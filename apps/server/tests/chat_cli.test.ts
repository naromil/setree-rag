// End-to-end REPL tests against the REAL src/index.ts --chat entry with a
// piped stdin (runChatCli has no in-process test today). The chat session now
// drives the in-process engine client (EngineClient): /help, /exit and the
// setup flow never touch the engine library, and /tools surfaces the loader
// error deterministically when SETR_ENGINE_LIB points at nothing — bun test
// never dlopens the real engine lib (unit coverage lives in engine.test.ts
// with a fake loader). Config is a tmp strict-schema file per the test;
// SETR_SERVER_CONFIG and SETR_ENGINE_LIB are scrubbed so ambient config
// cannot leak in.

import { describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { kDefaultChatConfigPath } from "../src/chat/config.ts";

const kAppRoot = join(import.meta.dir, "..");

// Strict config per src/chat/config.ts: chat.base_url (a dummy that is never
// contacted — /help, /exit and /tools never run a chat turn) + an empty
// engine section. No mcp.command: that key is retired.
function writeChatConfig(dir: string): string {
    const cfg = { chat: { base_url: "http://127.0.0.1:1/v1" }, mcp: {} };
    const path = join(dir, "chat.config.json");
    writeFileSync(path, JSON.stringify(cfg));
    return path;
}

// Spawns the real entry with piped stdin/stdout and waits for exit. The
// child env scrubs SETR_SERVER_CONFIG and SETR_ENGINE_LIB (empty counts as
// "not given"); explicit overrides are merged last.
async function runCli(
    args: string[],
    input: string,
    env?: Record<string, string>,
): Promise<{ code: number; stdout: string; stderr: string }> {
    const proc = Bun.spawn({
        cmd: [process.execPath, "run", join(kAppRoot, "src", "index.ts"), ...args],
        stdin: "pipe",
        stdout: "pipe",
        stderr: "pipe",
        cwd: kAppRoot,
        env: { ...process.env, SETR_SERVER_CONFIG: "", SETR_ENGINE_LIB: "", ...env },
    });
    proc.stdin.write(input);
    proc.stdin.end();
    const stdout = await new Response(proc.stdout).text();
    const stderr = await new Response(proc.stderr).text();
    const code = await proc.exited;
    return { code, stdout, stderr };
}

describe("runChatCli via the real entry (--chat)", () => {
    test("/help lists the commands and /exit prints bye and exits 0", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-chat-help-"));
        try {
            const cfg = writeChatConfig(dir);
            const { code, stdout } = await runCli(["--db", "x", "--chat", cfg], "/help\n/exit\n");
            expect(code).toBe(0);
            expect(stdout).toContain("/exit");
            expect(stdout).toContain("/quit");
            expect(stdout).toContain("/q");
            expect(stdout).toContain("/reset");
            expect(stdout).toContain("/tools");
            expect(stdout).toContain("/tool <name> [json-args]");
            expect(stdout).toContain("/config");
            expect(stdout).toContain("bye");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("/tools without a loadable engine lib surfaces the verbatim loader error", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-chat-tools-"));
        try {
            const cfg = writeChatConfig(dir);
            const { code, stdout } = await runCli(["--db", "x", "--chat", cfg], "/tools\n/exit\n", {
                SETR_ENGINE_LIB: "/nonexistent/setr-engine-test.so",
            });
            expect(code).toBe(0);
            expect(stdout).toContain(
                "[error] mcp: cannot load engine library (tried: /nonexistent/setr-engine-test.so):",
            );
            // The REPL survives the error and /exit still closes cleanly.
            expect(stdout).toContain("bye");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("/config saves to the RESOLVED path, never the default one", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-chat-save-"));
        try {
            const cfg = writeChatConfig(dir);
            const defaultExists = existsSync(kDefaultChatConfigPath);
            const defaultBefore = defaultExists ? statSync(kDefaultChatConfigPath).mtimeMs : 0;
            // /config walks the 18-field editor in kChatConfigFields order:
            // keep base_url, set Model, keep the remaining 16 fields.
            const editor = "\n" + "my-model\n" + "\n".repeat(16);
            const { code, stdout } = await runCli(
                ["--db", "x", "--chat", cfg],
                `/config\n${editor}/exit\n`,
            );
            expect(code).toBe(0);
            expect(stdout).toContain(`config saved to ${cfg} + reloaded`);
            // The user's file got the edit; the app default was not touched
            // (and never created when it did not exist).
            if (defaultExists) {
                expect(statSync(kDefaultChatConfigPath).mtimeMs).toBe(defaultBefore);
            } else {
                expect(existsSync(kDefaultChatConfigPath)).toBe(false);
            }
            const saved = JSON.parse(await Bun.file(cfg).text()) as {
                chat: { base_url: string; model?: string };
            };
            expect(saved.chat.base_url).toBe("http://127.0.0.1:1/v1");
            expect(saved.chat.model).toBe("my-model");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("bare --chat resolves SETR_SERVER_CONFIG into the same REPL", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-chat-bare-"));
        try {
            const cfg = writeChatConfig(dir);
            const { code, stdout } = await runCli(["--db", "x", "--chat"], "/help\n/exit\n", {
                SETR_SERVER_CONFIG: cfg,
            });
            expect(code).toBe(0);
            expect(stdout).toContain("/exit");
            expect(stdout).toContain("bye");
            expect(stdout).not.toContain("no chat config found");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);
});
