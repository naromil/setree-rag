// Role-dispatch tests against the REAL src/index.ts entry: the DEFAULT (no
// role positional) must be the stdio MCP server, `inspect` must be the
// one-shot dumps, and the formatting flags must stay inspect-only.
// The MCP role is probed with a poisoned SETR_ENGINE_LIB — bun test never
// dlopens the real engine lib (ADR-0026 §8), so `cannot load engine library`
// is the observable proof that the default role boots the engine instead of
// dumping the store.

import { describe, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const kAppRoot = join(import.meta.dir, "..");

// u64-LE-count-prefixed float32-LE vector, the store's blob layout
// (libs/store/src/sqlite_tree_store.cpp).
function floatBlob(values: number[]): Uint8Array {
    const buf = new Uint8Array(8 + values.length * 4);
    const view = new DataView(buf.buffer);
    view.setBigUint64(0, BigInt(values.length), true);
    values.forEach((value, i) => view.setFloat32(8 + i * 4, value, true));
    return buf;
}

// A minimal three-node store (root + two leaves) so the inspector produces a
// real dump and the MCP role has a loadable db to reach engine boot with.
function writeStore(dir: string): string {
    const path = join(dir, "tree.db");
    const db = new Database(path);
    db.run(
        "CREATE TABLE nodes (id INTEGER PRIMARY KEY, text TEXT NOT NULL, " +
            "is_leaf INTEGER NOT NULL, fidelity BLOB, loss REAL NOT NULL, " +
            "subtree_depth INTEGER NOT NULL, own_embedding BLOB)",
    );
    db.run(
        "CREATE TABLE edges (parent_id INTEGER NOT NULL, child_id INTEGER NOT NULL, " +
            "child_order INTEGER NOT NULL)",
    );
    db.run("CREATE TABLE root (node_id INTEGER NOT NULL)");
    const insert = db.prepare("INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?)");
    insert.run(0, "root text", 0, floatBlob([]), 0.5, 1, floatBlob([]));
    insert.run(1, "leaf one", 1, floatBlob([]), 0.25, 0, floatBlob([]));
    insert.run(2, "leaf two", 1, floatBlob([]), 0.125, 0, floatBlob([]));
    db.run("INSERT INTO edges VALUES (0, 1, 0), (0, 2, 1)");
    db.run("INSERT INTO root VALUES (0)");
    db.close();
    return path;
}

// Spawns the real entry with piped stdin/stdout and waits for exit.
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

const kInitialize =
    `{"jsonrpc":"2.0","id":1,"method":"initialize","params":` +
    `{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":` +
    `{"name":"roles-test","version":"0"}}}\n`;

describe("role dispatch via the real entry", () => {
    test("the default role (no positional) boots the MCP engine, never the inspector", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-roles-default-"));
        try {
            const db = writeStore(dir);
            const { code, stdout, stderr } = await runCli(["--db", db], kInitialize, {
                SETR_ENGINE_LIB: "/nonexistent/setr-engine-roles-test.so",
            });
            expect(code).toBe(1);
            // The store is loadable, so a bare dump would have succeeded; the
            // engine-boot failure is what proves the default role is the MCP
            // server.
            expect(stdout).toBe("");
            expect(stderr).toContain("setr-server: fatal: mcp: cannot load engine library");
            expect(stderr).toContain("/nonexistent/setr-engine-roles-test.so");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("the explicit mcp positional is the same role", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-roles-mcp-"));
        try {
            const db = writeStore(dir);
            const { code, stdout, stderr } = await runCli(["--db", db, "mcp"], kInitialize, {
                SETR_ENGINE_LIB: "/nonexistent/setr-engine-roles-test.so",
            });
            expect(code).toBe(1);
            expect(stdout).toBe("");
            expect(stderr).toContain("setr-server: fatal: mcp: cannot load engine library");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("inspect dumps the store", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-roles-inspect-"));
        try {
            const db = writeStore(dir);
            const { code, stdout, stderr } = await runCli(["--db", db, "inspect", "--flat"], "");
            expect(code).toBe(0);
            expect(stderr).toBe("");
            const rows = stdout.split("\n").filter((line) => line !== "");
            expect(rows.length).toBe(3);
            expect(rows[0]).toStartWith("[0] INTERNAL");
            expect(rows[0]).toContain('"root text"');
            expect(rows[1]).toStartWith("[1] LEAF");
            expect(rows[1]).toContain('"leaf one"');
            expect(rows[2]).toStartWith("[2] LEAF");
            expect(rows[2]).toContain('"leaf two"');
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("a host bind failure is a one-line setr-server error, not a raw stack trace", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-roles-bind-"));
        // Hold the port so the host role must fail to bind deterministically.
        const blocker = Bun.serve({
            hostname: "127.0.0.1",
            port: 0,
            fetch: () => new Response(""),
        });
        try {
            const db = writeStore(dir);
            const { code, stdout, stderr } = await runCli(
                ["--db", db, "host", "--port", String(blocker.port), "--no-open"],
                "",
            );
            expect(code).toBe(1);
            expect(stdout).toBe("");
            expect(stderr).toContain(`setr-server: cannot bind 127.0.0.1:${blocker.port}`);
            expect(stderr).toContain("try --port 0");
            // fail() renders one line; a leaked throw would print a stack.
            expect(stderr).not.toContain("at startHostServer");
            expect(stderr.trimEnd().split("\n").length).toBe(1);
        } finally {
            blocker.stop(true);
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);

    test("a formatting flag without inspect mode fails with the inspect hint", async () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-server-roles-guard-"));
        try {
            const db = writeStore(dir);
            const { code, stdout, stderr } = await runCli(["--db", db, "--json"], "");
            expect(code).toBe(1);
            expect(stdout).toBe("");
            expect(stderr).toContain("setr-server: option --json requires inspect mode");
            // fail(..., usage=true) appends the usage text, whose role line
            // documents the new positional.
            expect(stderr).toContain("Usage: setr-server --db <path> [inspect|host|mcp] [options]");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    }, 20_000);
});
