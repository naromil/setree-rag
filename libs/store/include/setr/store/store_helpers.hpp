#pragma once

// Store-side filesystem helpers for the destructive reset/switch sequence.
// Single source of truth for the SQLite sidecar suffix list (ADR-0010).
// Apps (apps/server/native — engine_ops.cpp and maintenance_worker.cpp) and the
// store tests share this header; libs remain deep modules (ADR-0007) — the
// header is pure filesystem, no new dependencies.

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "setr/store/sqlite_tree_store.hpp"

namespace setr::store {

// The three SQLite sidecar suffixes for a db file ("-wal", "-shm", "-journal").
// Reset/switch must remove the sidecars before the db file itself so any real
// failure leaves the old db intact for reopen. This array is the ONE list
// shared by apps/server/native/engine_ops.cpp and
// apps/server/native/maintenance_worker.cpp (previously triplicated and diverging).
inline constexpr std::array<std::string_view, 3> kSidecarSuffixes = {"-wal", "-shm", "-journal"};

// All sidecar paths for `db_path` (db_path + each suffix in kSidecarSuffixes).
inline std::vector<std::filesystem::path> sidecar_paths(const std::filesystem::path &db_path) {
    std::vector<std::filesystem::path> out;
    out.reserve(kSidecarSuffixes.size());
    for (const std::string_view suffix : kSidecarSuffixes) {
        out.emplace_back(db_path.string() + std::string(suffix));
    }
    return out;
}

// Removes every sidecar of `store` (the "-wal"/"-shm"/"-journal" siblings).
// Returns std::nullopt on success; on the first removal error reopens the
// store and returns the prefixed isError text ("<tool>: failed to remove
// sidecar ...: <ec.message()>"). An absent sidecar (clear error_code) counts
// as success. Shared by the reset/switch handlers and the maintenance worker.
inline std::optional<std::string> remove_store_sidecars(SqliteTreeStore &store,
                                                        std::string_view tool) {
    for (const std::filesystem::path &sidecar : sidecar_paths(store.db_path())) {
        std::error_code ec;
        std::filesystem::remove(sidecar, ec);
        if (ec) {
            store.reopen();
            return std::string(tool) + ": failed to remove sidecar " + sidecar.string() + ": " +
                   ec.message();
        }
    }
    return std::nullopt;
}

}  // namespace setr::store
