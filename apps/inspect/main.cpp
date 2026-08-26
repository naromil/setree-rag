// setr-inspect entry point: probe the database, load the tree, and
// dispatch to the inspect formatters. Boot order is deliberate — cheap
// CLI/help/existence checks first, then the read-only probe, then the store.
// Host mode (the `host` subcommand) shares that boot sequence, then serves the
// embedded web page over loopback HTTP; SIGINT/SIGTERM stop it cleanly.

// NOLINTNEXTLINE(misc-include-cleaner) -- POSIX sigaction/sigemptyset live in signal.h
#include <signal.h>

#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>

#include "host.hpp"
#include "inspect.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::inspect {

// usage_text() is defined in inspect.cpp (external linkage) but not exposed in
// the seam header; declare it here so main.cpp can print the usage text.
std::string usage_text();

namespace {

// The store's pinned "no nodes" message (SqliteTreeStore::load_tree,
// sqlite_tree_store.cpp) — a fresh database is a legal empty tree; anything
// else rethrows and fails fast.
constexpr const char *kEmptyStoreMessage =
    "SqliteTreeStore::load_tree: store holds no nodes (empty or never saved)";

// Signal flag: written ONLY by the async-signal-safe handler below (no
// close(), no I/O — nothing else), read by the server's run() loop.
volatile std::sig_atomic_t g_stop_flag = 0;

void handle_signal(int /*signum*/) {
    g_stop_flag = 1;
}

// Builds the Inspection snapshot from the store: read-only open, load_tree
// (the empty-store message becomes a VALID EMPTY Inspection, not an error),
// then calibration baselines, then the inspection walk. Boot and POST
// /api/reload share this single closure so their semantics are identical.
std::function<Inspection()> make_build_inspection(const Options &opts, bool root_row_present) {
    return [db_path = opts.db_path, root_row_present]() -> Inspection {
        store::SqliteTreeStore store(std::filesystem::path(db_path), /*read_only=*/true);

        core::Tree tree;
        try {
            tree = store.load_tree();
        } catch (const std::exception &e) {
            if (std::strcmp(e.what(), kEmptyStoreMessage) != 0) {
                throw;
            }
            // Empty store: load_inspection below yields a well-formed empty
            // Inspection (node_count 0, root_id 0) — it never sees a throw on
            // an empty tree (verified empirically in the smoke test).
        }

        auto [loss_baseline, fidelity_baseline] = store.load_calibration_baselines();
        return load_inspection(tree, loss_baseline, fidelity_baseline, /*wanted=*/std::nullopt,
                               root_row_present);
    };
}

// Host flow: serve the embedded web page + JSON API over loopback until
// SIGINT/SIGTERM. Fails loud at boot on any store or bind error.
int run_host(const Options &opts, bool root_row_present) {
    const std::function<Inspection()> build_inspection =
        make_build_inspection(opts, root_row_present);

    Inspection initial;
    try {
        initial = build_inspection();
    } catch (const std::exception &e) {
        fprintf(stderr, "setr-inspect: fatal: %s\n", e.what());
        return 1;
    }

    try {
        HostServer server(std::make_shared<Inspection>(std::move(initial)),
                          HostOptions{opts.port, opts.open_browser}, build_inspection);
        std::printf("Serving on http://127.0.0.1:%u/\n",
                    static_cast<unsigned int>(server.bound_port()));
        std::printf("press Ctrl-C to stop\n");
        std::fflush(stdout);  // prompt banner even when stdout is redirected

        // open_url forks: it must run BEFORE run() spawns any threads (fork of
        // a multi-threaded process is only safe when the child immediately
        // execs, which open_url guarantees).
        if (opts.open_browser) {
            server.open_url();
        }

        struct sigaction action{};
        action.sa_handler = handle_signal;
        sigemptyset(&action.sa_mask);
        action.sa_flags = 0;
        if (sigaction(SIGINT, &action, nullptr) != 0 || sigaction(SIGTERM, &action, nullptr) != 0) {
            fprintf(stderr, "setr-inspect: warning: failed to install signal handlers\n");
        }

        server.run(&g_stop_flag);
        std::printf("stopped\n");
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "setr-inspect: fatal: %s\n", e.what());
        return 1;
    }
}

}  // namespace

int run(int argc, char **argv) {
    Options opts;
    try {
        opts = parse_args(argc, argv);
    } catch (const std::invalid_argument &e) {
        fprintf(stderr, "setr-inspect: %s\n", e.what());
        fputs(usage_text().c_str(), stderr);
        return 1;
    }
    if (opts.help) {
        fputs(usage_text().c_str(), stdout);
        return 0;
    }
    if (!std::filesystem::exists(opts.db_path)) {
        fprintf(stderr, "setr-inspect: no such file: %s\n", opts.db_path.c_str());
        return 1;
    }
    const ProbeResult pr = probe_readonly_db(opts.db_path);
    if (pr.status == ProbeStatus::NotSqlite) {
        fprintf(stderr, "setr-inspect: not a SQLite database: %s\n", opts.db_path.c_str());
        return 1;
    }
    if (pr.status == ProbeStatus::MissingTable) {
        fprintf(stderr, "setr-inspect: missing table '%s' in %s\n", pr.missing_table.c_str(),
                opts.db_path.c_str());
        return 1;
    }

    // Host mode branches here: the boot sequence above (existence + probe) is
    // shared, and the non-host flow below stays untouched.
    if (opts.host) {
        return run_host(opts, pr.root_row_present);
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
        } catch (const std::exception &e) {
            if (std::strcmp(e.what(), kEmptyStoreMessage) == 0) {
                fputs("empty tree\n", stdout);
                return 0;
            }
            throw;
        }

        auto [loss_baseline, fidelity_baseline] = store.load_calibration_baselines();

        const Inspection ins = load_inspection(tree, loss_baseline, fidelity_baseline, opts.node_id,
                                               pr.root_row_present);

        if (opts.json) {
            fputs(format_json(ins, opts.full_vectors, opts.node_id).c_str(), stdout);
        } else if (opts.node_id.has_value()) {
            fputs(format_node_text(ins, *opts.node_id).c_str(), stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else if (opts.flat) {
            fputs(format_flat(ins, opts.truncate).c_str(), stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else if (opts.top_loss.has_value()) {
            fputs(format_top(ins, TopBy::Loss, *opts.top_loss, opts.truncate).c_str(), stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else if (opts.top_fidelity.has_value()) {
            fputs(format_top(ins, TopBy::Fidelity, *opts.top_fidelity, opts.truncate).c_str(),
                  stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else if (opts.top_faithfulness.has_value()) {
            fputs(
                format_top(ins, TopBy::Faithfulness, *opts.top_faithfulness, opts.truncate).c_str(),
                stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        } else {
            fputs(format_dump(ins, opts.truncate).c_str(), stdout);
            fputs(format_warnings(ins).c_str(), stdout);
        }
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "setr-inspect: fatal: %s\n", e.what());
        return 1;
    }
}

}  // namespace setr::inspect

int main(int argc, char **argv) {
    return setr::inspect::run(argc, argv);
}
