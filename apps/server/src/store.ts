// Read-only SQLite access for setr-server.
// Mirrors the SqliteTreeStore load path (libs/store/src/sqlite_tree_store.cpp):
// nodes SELECT ORDER BY id, little-endian blob vectors (u64 LE count followed
// by float32 LE values), dense id remap, edges ORDER BY parent_id/child_order,
// root row (a missing row while nodes exist is corrupt). Opened with
// readonly:true; never writes.

import { Database } from "bun:sqlite";

// Pinned empty-store message (sqlite_tree_store.hpp kEmptyStoreMessage): a
// zero-node store is a legal empty tree, anything else fails fast.
export const kEmptyStoreMessage =
    "SqliteTreeStore::load_tree: store holds no nodes (empty or never saved)";

export type ProbeStatus = "ok" | "not-sqlite" | "missing-table" | "cannot-open";

export interface ProbeResult {
    status: ProbeStatus;
    missingTable: string;
    rootRowPresent: boolean;
    /** The sqlite detail behind a "cannot-open" failure (empty otherwise). */
    detail: string;
}

// Pre-flight probe mirroring probe_readonly_db: open read-only, require the
// nodes/edges/root tables, report whether the root table holds a row.
// A file that cannot be OPENED (permissions, a locked db) is distinguished
// from one that opens but is not a SQLite database — the two need different
// diagnostics.
export function probeReadonlyDb(path: string): ProbeResult {
    let db: Database;
    try {
        db = new Database(path, { readonly: true });
    } catch (e) {
        return {
            status: "cannot-open",
            missingTable: "",
            rootRowPresent: false,
            detail: e instanceof Error ? e.message : String(e),
        };
    }
    try {
        // A bad header only fails once a statement runs, so probe with one:
        // "file is not a database" is the not-a-SQLite signal.
        try {
            db.query("PRAGMA schema_version").get();
        } catch {
            return { status: "not-sqlite", missingTable: "", rootRowPresent: false, detail: "" };
        }
        for (const table of ["nodes", "edges", "root"]) {
            let row: unknown;
            try {
                row = db
                    .query("SELECT name FROM sqlite_master WHERE type='table' AND name=?")
                    .get(table);
            } catch {
                return {
                    status: "not-sqlite",
                    missingTable: "",
                    rootRowPresent: false,
                    detail: "",
                };
            }
            if (row === null || row === undefined) {
                return {
                    status: "missing-table",
                    missingTable: table,
                    rootRowPresent: false,
                    detail: "",
                };
            }
        }
        let rootRow: unknown;
        try {
            rootRow = db.query("SELECT node_id FROM root LIMIT 1").get();
        } catch {
            return { status: "not-sqlite", missingTable: "", rootRowPresent: false, detail: "" };
        }
        return {
            status: "ok",
            missingTable: "",
            rootRowPresent: rootRow !== null && rootRow !== undefined,
            detail: "",
        };
    } finally {
        db.close();
    }
}

export interface LoadedNode {
    id: number;
    text: string;
    isLeaf: boolean;
    fidelity: number[];
    loss: number;
    subtreeDepth: number;
    embedding: number[];
    childIds: number[];
}

export interface LoadedTree {
    nodes: LoadedNode[];
    root: number;
}

function blobView(value: unknown): DataView {
    if (value === null || value === undefined) {
        return new DataView(new ArrayBuffer(0));
    }
    const bytes = Buffer.from(value as Uint8Array);
    return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

// Reads one u64-LE-count-prefixed float32-LE vector, failing fast on
// truncation like the C++ BlobReader.
function readFloatVector(view: DataView, what: string): number[] {
    const len = view.byteLength;
    if (len < 8) {
        throw new Error(`SqliteTreeStore: corrupt ${what}: truncated blob`);
    }
    const count = Number(view.getBigUint64(0, true));
    if (!Number.isSafeInteger(count) || count < 0) {
        throw new Error(`SqliteTreeStore: corrupt ${what}: implausible float count`);
    }
    if (8 + count * 4 > len) {
        throw new Error(`SqliteTreeStore: corrupt ${what}: truncated blob`);
    }
    const out: number[] = new Array<number>(count);
    for (let i = 0; i < count; i++) {
        out[i] = view.getFloat32(8 + i * 4, true);
    }
    return out;
}

interface NodeRow {
    id: number;
    text: string;
    is_leaf: number;
    fidelity: Uint8Array | null;
    loss: number;
    subtree_depth: number;
    own_embedding: Uint8Array | null;
}

interface EdgeRow {
    parent_id: number;
    child_id: number;
}

interface RootRow {
    node_id: number;
}

interface CountRow {
    c: number;
}

export function openReadonly(path: string): Database {
    try {
        return new Database(path, { readonly: true });
    } catch (e) {
        const detail = e instanceof Error ? e.message : String(e);
        throw new Error(`SqliteTreeStore: cannot open '${path}': ${detail}`, { cause: e });
    }
}

// Loads the reachable tree through a stored-id to dense-id remap (stored ids
// can have gaps after rebuilds; the arena hands out 0..N-1 in ORDER BY id).
export function loadTree(db: Database): LoadedTree {
    const counted = db.query("SELECT COUNT(*) AS c FROM nodes").get() as CountRow;
    if (counted.c === 0) {
        throw new Error(kEmptyStoreMessage);
    }

    const rows = db
        .query(
            "SELECT id, text, is_leaf, fidelity, loss, subtree_depth, own_embedding " +
                "FROM nodes ORDER BY id",
        )
        .all() as NodeRow[];

    const nodes: LoadedNode[] = rows.map((row, index) => ({
        id: index,
        text: row.text,
        isLeaf: row.is_leaf !== 0,
        fidelity: readFloatVector(blobView(row.fidelity), "node fidelity blob"),
        loss: Math.fround(row.loss),
        subtreeDepth: row.subtree_depth,
        embedding: readFloatVector(blobView(row.own_embedding), "own_embedding blob"),
        childIds: [],
    }));
    const remap = new Map<number, number>();
    rows.forEach((row, index) => {
        remap.set(row.id, index);
    });
    const remapped = (stored: number, what: string): number => {
        const dense = remap.get(stored);
        if (dense === undefined) {
            throw new RangeError(
                `SqliteTreeStore: corrupt ${what}: references node id ${stored} ` +
                    "that is not among the saved nodes",
            );
        }
        return dense;
    };

    const edges = db
        .query("SELECT parent_id, child_id FROM edges ORDER BY parent_id, child_order")
        .all() as EdgeRow[];
    for (const edge of edges) {
        nodes[remapped(edge.parent_id, "edge")]!.childIds.push(remapped(edge.child_id, "edge"));
    }

    // The nodes table is non-empty (checked above), so a missing root row is a
    // corrupt store: throwing (the C++ load's shape) beats handing back the
    // arena's default root 0, which the inspector and retrieve would report as a
    // plausible one-node tree.
    const rootRow = db.query("SELECT node_id FROM root LIMIT 1").get() as RootRow | null;
    if (rootRow === null || rootRow === undefined) {
        throw new Error(
            `SqliteTreeStore: corrupt root row: store holds ${nodes.length} node(s) but no root row`,
        );
    }
    const root = remapped(rootRow.node_id, "root row");
    return { nodes, root };
}
