// Store-load behavior tests (src/store.ts): the SqliteTreeStore mirror load.
// They pin the observable contract of a load — dense id remap over gapped
// stored ids, the empty-store message, and the fail-fast errors on corrupt
// blobs / dangling edges / a missing root row — none of which the CLI happy
// path exercises.
//
// The fixture writes the schema the C++ store writes (nodes/edges/root) with
// u64-LE-count-prefixed float32-LE vector blobs. Every store lives in a fresh
// temp dir; nothing is shared between tests.

import { describe, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
    kEmptyStoreMessage,
    loadTree,
    openReadonly,
    probeReadonlyDb,
    type LoadedTree,
} from "../src/store.ts";

function floatBlob(values: number[]): Uint8Array {
    const buf = new Uint8Array(8 + values.length * 4);
    const view = new DataView(buf.buffer);
    view.setBigUint64(0, BigInt(values.length), true);
    values.forEach((value, i) => view.setFloat32(8 + i * 4, value, true));
    return buf;
}

function createSchema(db: Database): void {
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
}

// Builds one store in a temp dir and removes it when the test body returns.
function withStore<T>(build: (db: Database) => void, body: (path: string) => T): T {
    const dir = mkdtempSync(join(tmpdir(), "setr-store-"));
    try {
        const path = join(dir, "tree.db");
        const db = new Database(path);
        createSchema(db);
        build(db);
        db.close();
        return body(path);
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
}

function insertNodes(db: Database): ReturnType<Database["prepare"]> {
    return db.prepare("INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?)");
}

function loadFrom(path: string): LoadedTree {
    const db = openReadonly(path);
    try {
        return loadTree(db);
    } finally {
        db.close();
    }
}

describe("loadTree", () => {
    test("remaps gapped stored ids to dense 0..N-1 and rewires root and edges", () => {
        withStore(
            (db) => {
                // Stored ids 10/40/90: the arena hands out gapped ids after
                // rebuilds, so the load must expose them dense.
                const insert = insertNodes(db);
                insert.run(10, "root", 0, floatBlob([0.25, 0]), 0.5, 1, floatBlob([1, 0]));
                insert.run(40, "leaf a", 1, floatBlob([]), 0.25, 0, floatBlob([0.5, 0.5]));
                insert.run(90, "leaf b", 1, floatBlob([]), 0.125, 0, floatBlob([0, 1]));
                db.run("INSERT INTO edges VALUES (10, 40, 0), (10, 90, 1)");
                db.run("INSERT INTO root VALUES (10)");
            },
            (path) => {
                const tree = loadFrom(path);
                expect(tree.nodes.map((node) => node.id)).toEqual([0, 1, 2]);
                expect(tree.nodes.map((node) => node.text)).toEqual(["root", "leaf a", "leaf b"]);
                expect(tree.root).toBe(0);
                expect(tree.nodes[0]!.childIds).toEqual([1, 2]);
                expect(tree.nodes[1]!.childIds).toEqual([]);
                // Vectors survive the remap with their float32 payload intact.
                expect(tree.nodes[0]!.fidelity).toEqual([0.25, 0]);
                expect(tree.nodes[1]!.embedding).toEqual([0.5, 0.5]);
            },
        );
    });

    test("an empty store reports the pinned empty-store message", () => {
        withStore(
            () => {},
            (path) => {
                expect(() => loadFrom(path)).toThrow(kEmptyStoreMessage);
            },
        );
    });

    test("an edge referencing a missing node fails fast naming the stored id", () => {
        withStore(
            (db) => {
                const insert = insertNodes(db);
                insert.run(0, "root", 0, floatBlob([]), 0, 1, floatBlob([]));
                insert.run(1, "leaf", 1, floatBlob([]), 0, 0, floatBlob([]));
                db.run("INSERT INTO edges VALUES (0, 1, 0), (0, 7, 1)");
                db.run("INSERT INTO root VALUES (0)");
            },
            (path) => {
                expect(() => loadFrom(path)).toThrow(
                    "SqliteTreeStore: corrupt edge: references node id 7 that is not among the saved nodes",
                );
            },
        );
    });

    test("a truncated fidelity blob fails fast", () => {
        // Claims 4 values, carries 1.
        const truncated = new Uint8Array(8 + 4);
        new DataView(truncated.buffer).setBigUint64(0, 4n, true);
        withStore(
            (db) => {
                insertNodes(db).run(0, "root", 0, truncated, 0, 1, floatBlob([]));
                db.run("INSERT INTO root VALUES (0)");
            },
            (path) => {
                expect(() => loadFrom(path)).toThrow(
                    "SqliteTreeStore: corrupt node fidelity blob: truncated blob",
                );
            },
        );
    });

    test("an implausible float count fails fast", () => {
        const implausible = new Uint8Array(8);
        new DataView(implausible.buffer).setBigUint64(0, 2n ** 62n, true);
        withStore(
            (db) => {
                insertNodes(db).run(0, "root", 0, implausible, 0, 1, floatBlob([]));
                db.run("INSERT INTO root VALUES (0)");
            },
            (path) => {
                expect(() => loadFrom(path)).toThrow(
                    "SqliteTreeStore: corrupt node fidelity blob: implausible float count",
                );
            },
        );
    });

    test("a missing root row fails fast naming the node count", () => {
        withStore(
            (db) => {
                const insert = insertNodes(db);
                insert.run(0, "root", 0, floatBlob([]), 0, 1, floatBlob([]));
                insert.run(1, "leaf", 1, floatBlob([]), 0, 0, floatBlob([]));
                db.run("INSERT INTO edges VALUES (0, 1, 0)");
            },
            (path) => {
                // The C++ load throws the same shape: nodes present but no root row
                // is a corrupt store, not a one-node tree rooted at 0.
                expect(() => loadFrom(path)).toThrow(
                    "SqliteTreeStore: corrupt root row: store holds 2 node(s) but no root row",
                );
            },
        );
    });
});

describe("probeReadonlyDb", () => {
    test("a non-SQLite file is not-sqlite (it opens, the header is wrong)", () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-probe-text-"));
        try {
            const path = join(dir, "notes.txt");
            Bun.write(path, "plain text, no sqlite header\n");
            const probe = probeReadonlyDb(path);
            expect(probe.status).toBe("not-sqlite");
            expect(probe.detail).toBe("");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    });

    test("a database missing a required table is missing-table with its name", () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-probe-notable-"));
        try {
            const path = join(dir, "tree.db");
            const db = new Database(path);
            db.run("CREATE TABLE edges (parent_id INTEGER)");
            db.run("CREATE TABLE root (node_id INTEGER)");
            db.close();
            const probe = probeReadonlyDb(path);
            expect(probe.status).toBe("missing-table");
            expect(probe.missingTable).toBe("nodes");
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    });

    test("an unopenable path is cannot-open with the sqlite detail, not 'not a SQLite database'", () => {
        const dir = mkdtempSync(join(tmpdir(), "setr-probe-cannotopen-"));
        try {
            // A directory exists but sqlite cannot open it as a database.
            const probe = probeReadonlyDb(dir);
            expect(probe.status).toBe("cannot-open");
            expect(probe.detail).not.toBe("");
            expect(probe.rootRowPresent).toBe(false);
        } finally {
            rmSync(dir, { recursive: true, force: true });
        }
    });

    test("a well-formed store probes ok and reports the root row", () => {
        withStore(
            (db) => {
                insertNodes(db).run(0, "root", 1, floatBlob([]), 0, 0, floatBlob([]));
                db.run("INSERT INTO root VALUES (0)");
            },
            (path) => {
                const probe = probeReadonlyDb(path);
                expect(probe.status).toBe("ok");
                expect(probe.rootRowPresent).toBe(true);
                expect(probe.missingTable).toBe("");
                expect(probe.detail).toBe("");
            },
        );
    });

    test("an existing store with an EMPTY root table probes ok but without a root row", () => {
        // The probe must not conflate "no root row" with "not a store":
        // rootRowPresent is what the caller warns on. The load itself rejects the
        // store (see the loadTree case above).
        withStore(
            (db) => {
                insertNodes(db).run(0, "root", 1, floatBlob([]), 0, 0, floatBlob([]));
            },
            (path) => {
                const probe = probeReadonlyDb(path);
                expect(probe.status).toBe("ok");
                expect(probe.rootRowPresent).toBe(false);
                expect(() => loadFrom(path)).toThrow(
                    "SqliteTreeStore: corrupt root row: store holds 1 node(s) but no root row",
                );
            },
        );
    });
});
