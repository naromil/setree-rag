// tree-rag-inspect entry point: probe the database, load the tree, and
// dispatch to the inspect formatters. Boot order is deliberate — cheap
// CLI/help/existence checks first, then the read-only probe, then the store.

#include <cstdio>
#include <cstring>
#include <filesystem>

#include "inspect.hpp"
#include "tree_rag/store/sqlite_tree_store.hpp"

namespace tree_rag::inspect {

// usage_text() is defined in inspect.cpp (external linkage) but not exposed in
// the seam header; declare it here so main.cpp can print the usage text.
std::string usage_text();

namespace {

// The store's pinned "no nodes" message (SqliteTreeStore::load_tree,
// sqlite_tree_store.cpp) — a fresh database is a legal empty tree; anything
// else rethrows and fails fast.
constexpr const char* kEmptyStoreMessage =
    "SqliteTreeStore::load_tree: store holds no nodes (empty or never saved)";

}  // namespace

int run(int argc, char** argv) {
    Options opts;
    try {
        opts = parse_args(argc, argv);
    } catch (const std::invalid_argument& e) {
        fprintf(stderr, "tree-rag-inspect: %s\n", e.what());
        fputs(usage_text().c_str(), stderr);
        return 1;
    }
    if (opts.help) {
        fputs(usage_text().c_str(), stdout);
        return 0;
    }
    if (!std::filesystem::exists(opts.db_path)) {
        fprintf(stderr, "tree-rag-inspect: no such file: %s\n",
                opts.db_path.c_str());
        return 1;
    }
    const ProbeResult pr = probe_readonly_db(opts.db_path);
    if (pr.status == ProbeStatus::NotSqlite) {
        fprintf(stderr, "tree-rag-inspect: not a SQLite database: %s\n",
                opts.db_path.c_str());
        return 1;
    }
    if (pr.status == ProbeStatus::MissingTable) {
        fprintf(stderr, "tree-rag-inspect: missing table '%s' in %s\n",
                pr.missing_table.c_str(), opts.db_path.c_str());
        return 1;
    }

    try {
        // Read-only: inspect must never create or modify the database file; the
        // pre-flight probe above pinned the "missing table"/"not a SQLite
        // database" failures before we ever get here.
        store::SqliteTreeStore store(std::filesystem::path(opts.db_path),
                                     /*read_only=*/true);

        core::Tree tree;
        try {
            tree = store.load_tree();
        } catch (const std::exception& e) {
            if (std::strcmp(e.what(), kEmptyStoreMessage) == 0) {
                fputs("empty tree\n", stdout);
                return 0;
            }
            throw;
        }

        auto [loss_baseline, fidelity_baseline] =
            store.load_calibration_baselines();

        const Inspection ins = load_inspection(tree, loss_baseline,
                                               fidelity_baseline, opts.node_id,
                                               pr.root_row_present);

        if (opts.json) {
            fputs(format_json(ins, opts.full_vectors, opts.node_id).c_str(),
                  stdout);
        } else if (opts.node_id.has_value()) {
            fputs(format_node_text(ins, *opts.node_id).c_str(), stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else if (opts.flat) {
            fputs(format_flat(ins, opts.truncate).c_str(), stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else if (opts.top_loss.has_value()) {
            fputs(format_top(ins, true, *opts.top_loss, opts.truncate).c_str(),
                  stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else if (opts.top_fidelity.has_value()) {
            fputs(format_top(ins, false, *opts.top_fidelity, opts.truncate)
                      .c_str(),
                  stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else {
            fputs(format_dump(ins, opts.truncate).c_str(), stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "tree-rag-inspect: fatal: %s\n", e.what());
        return 1;
    }
}

}  // namespace tree_rag::inspect

int main(int argc, char** argv) {
    return tree_rag::inspect::run(argc, argv);
}
