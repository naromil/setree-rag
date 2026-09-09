// End-to-end REPL tests against the REAL src/index.ts --chat entry with a
// piped stdin (runChatCli has no in-process test today). The MCP server is
// the real echo fixture (tests/chat/mcp_echo_server.ts), lazy-spawned only
// by /tools and /tool — /help and /exit never spawn it, so those need no
// real binary beyond bun itself. Config is a tmp strict-schema file per the
// test; SETR_INSPECT_CONFIG is scrubbed so ambient config cannot leak in.

import { describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const kAppRoot = join(import.meta.dir, "..");

// Strict config per src/chat/config.ts. base_url is a dummy that is never
// contacted: /help, /exit, /tools and /tool only exercise the MCP side.
function writeEchoConfig(dir: string): string {
    const cfg = {
        chat: { base_url: "http://127.0.0.1:1/v1" },
        mcp: {
            command: process.execPath,
            args: ["run", join(import.meta.dir, "chat", "mcp_echo_server.ts")],
            init_timeout_s: 10,
        },
    };
    const path = join(dir, "chat.config.json");
    writeFileSync(path, JSON.stringify(cfg));
    return path;
}

// Spawns the real entry with piped stdin/stdout and waits for exit. The
// child env scrubs SETR_INSPECT_CONFIG (empty counts as "not given"); an
// explicit override is merged last for the bare-`--chat` case.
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
        env: { ...process.env, SETR_INSPECT_CONFIG: "", ...env },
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
        const dir = mkdtempSync(join(tmpdir(), "setr-inspect-chat-help-"));
        try {
            const cfg = writeEchoConfig(dir);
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

    test("/tools lists the echo tool and /tool echo prints its input schema", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-inspect-chat-tools-"));
        try {
            const cfg = writeEchoConfig(dir);
            const { code, stdout } = await runCli(
                ["--db", "x", "--chat", cfg],
                "/tools\n/tool echo\n/exit\n",
            );
            expect(code).toBe(0);
            expect(stdout).toContain("echo — Echoes its arguments back as JSON text.");
            // /tool <name> without json-args prints the descriptor schema
            // (web Chat-tab template parity) instead of running with {}.
            expect(stdout).toContain('"type": "object"');
            expect(stdout).toContain('"properties": {}');
            expect(stdout).toContain('"additionalProperties": true');
            // /tools stays name — description only; no schema dump there.
            expect(stdout.indexOf("additionalProperties")).toBeGreaterThan(
                stdout.indexOf("echo —"),
            );
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("/tool echo with json-args runs the tool manually", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-inspect-chat-toolrun-"));
        try {
            const cfg = writeEchoConfig(dir);
            const { code, stdout } = await runCli(
                ["--db", "x", "--chat", cfg],
                '/tool echo {"n": 3, "tag": "x"}\n/exit\n',
            );
            expect(code).toBe(0);
            expect(stdout).toContain("[manual] (manual tool run echo isError=false)");
            expect(stdout).toContain('{"n":3,"tag":"x"}');
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("/tool with an unknown name prints the manual-runner error event", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-inspect-chat-badtool-"));
        try {
            const cfg = writeEchoConfig(dir);
            const { code, stdout } = await runCli(
                ["--db", "x", "--chat", cfg],
                "/tool no-such-tool\n/exit\n",
            );
            expect(code).toBe(0);
            expect(stdout).toContain("[error] unknown tool no-such-tool");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("bare --chat resolves SETR_INSPECT_CONFIG into the same REPL", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-inspect-chat-bare-"));
        try {
            const cfg = writeEchoConfig(dir);
            const { code, stdout } = await runCli(["--db", "x", "--chat"], "/help\n/exit\n", {
                SETR_INSPECT_CONFIG: cfg,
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
