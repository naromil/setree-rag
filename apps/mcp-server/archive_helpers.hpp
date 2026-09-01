// Shared reset/switch archive helpers (apps layer — both mcp_server_tools.cpp
// and maintenance_worker.cpp use these; ADR-0007: apps are the wiring points).
//
// The reset handler performs the FILESYSTEM-SAFE argument guards up front
// (validate_archive_destination) and enqueues; the worker re-runs the FULL
// guard set plus the archive copy at apply time (archive_current_db), including
// the db-access guards (read-only store, WAL journal-mode PRAGMA) that must run
// on the worker thread while it owns the store connection. setr_switch stays
// fully handler-side and uses both helpers directly.
#pragma once

#include <cctype>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "setr/store/sqlite_tree_store.hpp"
#include "setr/store/store_helpers.hpp"

namespace setr::app {

// Canonical blank predicate — byte-identical to the copies in
// libs/maintain/src/{insert_leaf,build_tree}.cpp and apps/benchmark/corpus.cpp
// (ADR-0007: no cross-lib helper to avoid coupling).
inline bool is_blank(std::string_view text) {
    for (const char c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

// The db's canonical sidecar paths (the ONE list lives in
// store::kSidecarSuffixes; this is a local readability wrapper).
inline std::vector<std::filesystem::path> db_sidecars(const std::filesystem::path &db_path) {
    return store::sidecar_paths(db_path);
}

// The FILESYSTEM-SAFE archive-destination guards shared by the reset handler
// (worker path) and the archive helper: blank, canonical self/sidecar, exists
// (no clobber). No db access — safe to run on the handler thread. Returns
// nullopt on success, or the full prefixed isError text on any refusal.
inline std::optional<std::string> validate_archive_destination(const store::SqliteTreeStore &store,
                                                               const std::string &archive_path,
                                                               std::string_view tool) {
    // Guard 1 — blank is a usage error (mirrors the `--config ""` strictness).
    if (is_blank(archive_path)) {
        return std::string(tool) + ": archive_path must not be blank";
    }
    // Guard 2 — the archive destination must not be (canonically) the db or any
    // of its sidecars (the copy would clobber the live store). The db path is
    // canonicalized once; the sidecars derive from that canonical form so every
    // comparison shares a single resolution.
    const std::filesystem::path canonical_db = std::filesystem::weakly_canonical(store.db_path());
    const std::filesystem::path dest = std::filesystem::weakly_canonical(archive_path);
    if (dest == canonical_db) {
        return std::string(tool) + ": archive_path must not be the store db file";
    }
    for (const std::filesystem::path &sidecar : db_sidecars(canonical_db)) {
        if (dest == std::filesystem::weakly_canonical(sidecar)) {
            return std::string(tool) + ": archive_path must not be a store sidecar (" +
                   sidecar.string() + ")";
        }
    }
    // Guard 3 — no clobber: the archive destination must not exist.
    if (std::filesystem::exists(dest)) {
        return std::string(tool) + ": archive_path already exists — refusing to clobber";
    }
    return std::nullopt;
}

// The FULL archive guard set plus the copy: the filesystem-safe guards above,
// then the WAL journal-mode guard (db access — a WAL-mode store's `-wal` file
// would carry uncheckpointed pages), then the copy. The copy happens BEFORE any
// destructive step (failure atomicity): a refusal or copy failure leaves the
// store open and untouched. `tool` names the calling tool ("reset" /
// "setr_switch") so reset's pinned texts stay byte-identical while switch reuses
// the same guards. MUST run on the worker thread (or under the writer mutex)
// while the store connection is quiescent.
inline std::optional<std::string> archive_current_db(const store::SqliteTreeStore &store,
                                                     const std::string &archive_path,
                                                     std::string_view tool) {
    if (const std::optional<std::string> error =
            validate_archive_destination(store, archive_path, tool)) {
        return error;
    }
    // Guard 4 — archiving is only supported for rollback-journal dbs; a WAL-mode
    // store's `-wal` file would carry uncheckpointed pages.
    if (store.journal_mode() == "wal") {
        return std::string(tool) + " supports rollback-journal dbs";
    }
    try {
        std::filesystem::copy_file(store.db_path(), archive_path,
                                   std::filesystem::copy_options::none);
    } catch (const std::filesystem::filesystem_error &ex) {
        return std::string(tool) + ": archive copy failed: " + std::string(ex.what());
    }
    return std::nullopt;
}

// The read-only guard: a read-only store can never be reset or switched (its
// connection stays read-only across reopen and its file must be deleted/
// replaced). Returns nullopt for a writable store, or the full prefixed isError
// text ("reset requires a read-write store" / "setr_switch requires a
// read-write store"). db access — the reset handler defers it to the worker at
// apply time; setr_switch keeps it handler-side.
inline std::optional<std::string> require_read_write_store(const store::SqliteTreeStore &store,
                                                           std::string_view tool) {
    if (store.read_only()) {
        return std::string(tool) + " requires a read-write store";
    }
    return std::nullopt;
}

}  // namespace setr::app
