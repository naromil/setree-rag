// Shared boot for both setr-inspect-js entries (src/index.ts and
// src/serve.ts), mirroring the boot order in apps/inspect/main.cpp run():
// cheap existence check first, then the read-only probe, then the store
// read. Both entries share the one buildInspection closure the way boot and
// POST /api/reload share make_build_inspection in main.cpp.
//
// Errors are thrown as bare messages (no `setr-inspect: ` prefix, no usage
// text); each entry owns its fail() formatting so the CLI surface stays
// byte-identical to the C++ binary.

import { existsSync } from "node:fs";

import { loadInspection, type Inspection } from "./inspect.ts";
import {
    kEmptyStoreMessage,
    loadTree,
    openReadonly,
    probeReadonlyDb,
    type ProbeResult,
} from "./store.ts";

/** Existence check + read-only probe. Throws the exact C++ failure body. */
export function checkStoreFile(dbPath: string): ProbeResult {
    if (!existsSync(dbPath)) {
        throw new Error(`no such file: ${dbPath}`);
    }
    const probe = probeReadonlyDb(dbPath);
    if (probe.status === "not-sqlite") {
        throw new Error(`not a SQLite database: ${dbPath}`);
    }
    if (probe.status === "missing-table") {
        throw new Error(`missing table '${probe.missingTable}' in ${dbPath}`);
    }
    return probe;
}

/** The single Inspection builder both entries (and POST /api/reload) share. */
export function makeBuildInspection(dbPath: string, rootRowPresent: boolean): () => Inspection {
    return () => {
        const db = openReadonly(dbPath);
        try {
            return loadInspection(loadTree(db), undefined, rootRowPresent);
        } catch (e) {
            if (e instanceof Error && e.message === kEmptyStoreMessage) {
                return loadInspection({ nodes: [], root: 0 }, undefined, rootRowPresent);
            }
            throw e;
        } finally {
            db.close();
        }
    };
}
