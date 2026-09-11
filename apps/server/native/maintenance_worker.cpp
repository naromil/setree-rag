#include "maintenance_worker.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include "archive_helpers.hpp"
#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/insert_leaf.hpp"
#include "setr/store/store_helpers.hpp"

namespace {
constexpr auto kQuiescenceWindow = std::chrono::milliseconds(500);
// The quiescence wait is a poll (std::atomic::wait has no timeout), so stop()
// latency while the worker is inside the debounce window is bounded by this
// interval.
constexpr auto kDebouncePoll = std::chrono::milliseconds(10);
}  // namespace

namespace setr::app {

MaintenanceWorker::MaintenanceWorker(core::Tree &tree, const core::Embedder &embedder,
                                     const maintain::TargetLLM *llm, store::SqliteTreeStore &store,
                                     core::Calibration &calib, float epsilon,
                                     int faithfulness_threshold, std::size_t max_concurrency,
                                     std::mutex &mutation_mutex, float resolution,
                                     std::size_t k_neighbors,
                                     std::atomic<std::shared_ptr<const core::Tree>> *snapshot)
    : tree_(tree), embedder_(embedder), llm_(llm), store_(store), calib_(calib), epsilon_(epsilon),
      faithfulness_threshold_(faithfulness_threshold), max_concurrency_(max_concurrency),
      mutation_mutex_(mutation_mutex), resolution_(resolution), k_neighbors_(k_neighbors),
      snapshot_(snapshot) {
    // Startup single-threaded, no lock needed; drain_once holds mutation_mutex_
    // for whole drain. `tree_` is whatever arena the caller owns; the engine
    // passes the one `load_tree` produced, so the oracle is read in the
    // LoadedTree id space (see OracleIdSpace) — the store checks the claim's
    // shape against `tree_` and throws rather than returning misaddressed ids.
    //
    // POLICY (deliberate, and the reason this catch is broader than the store's
    // philosophy): the STORE throws on a caller/space contradiction because that
    // is a bug the caller must fix; the WORKER catches it and degrades to an
    // empty oracle because a worker that died at boot would take the whole engine
    // with it, and the degraded outcome is safe and self-correcting — no oracle
    // means the next pass full-rebuilds and rewrites the table. The claim is also
    // correct by construction here (this is the arena load_tree just produced, so
    // the sizes agree whenever an oracle exists), so the degrade path is expected
    // to be unreachable rather than routine; it exists so that being wrong is
    // survivable. The same policy governs the two reload sites below.
    try {
        hierarchy_ = store_.load_hierarchy_state(tree_, store::OracleIdSpace::LoadedTree);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "MaintenanceWorker: failed to load hierarchy: %s\n", e.what());
        hierarchy_ = core::HierarchyState{};
    }
}

MaintenanceWorker::~MaintenanceWorker() {
    stop();
    // Reclaim any node pushed after stop()'s exchange (never drained; enqueue's
    // up-front stop_ check makes this a rare race).
    free_list(head_.exchange(nullptr));
}

void MaintenanceWorker::enqueue_insert(std::string assertion) {
    push_mutation(InsertMutation{std::move(assertion)});
}

void MaintenanceWorker::enqueue_build(std::vector<std::string> assertions) {
    push_mutation(BuildMutation{std::move(assertions)});
}

void MaintenanceWorker::enqueue_reset(std::optional<std::string> archive_path) {
    push_mutation(ResetMutation{std::move(archive_path)});
}

void MaintenanceWorker::request_maintain() {
    maintenance_requested_.store(true, std::memory_order_release);
    wake_seq_.fetch_add(1, std::memory_order_release);
    wake_seq_.notify_one();
}

bool MaintenanceWorker::is_idle() {
    return head_.load(std::memory_order_acquire) == nullptr &&
           !draining_.load(std::memory_order_acquire) &&
           !maintenance_requested_.load(std::memory_order_acquire);
}

// Lock-free MPSC push: allocate the node, then CAS it onto the atomic head
// (Treiber-stack style). Never blocks, never takes a lock. The worker is woken
// via wake_seq_ (std::atomic::wait) — a notify can never be lost between the
// worker's value check and its block, which a plain condition_variable with a
// lock-free producer side could not guarantee.
void MaintenanceWorker::push_mutation(Mutation &&mutation) {
    // A stopped worker never drains again: drop the mutation up front (the
    // destructor reclaims any node that races this check).
    if (stop_.load(std::memory_order_acquire)) {
        return;
    }
    MutationNode *node = new MutationNode{std::move(mutation)};
    MutationNode *expected = head_.load(std::memory_order_relaxed);
    do {
        node->next.store(expected, std::memory_order_relaxed);
    } while (!head_.compare_exchange_weak(expected, node, std::memory_order_release,
                                          std::memory_order_relaxed));
    wake_seq_.fetch_add(1, std::memory_order_release);
    wake_seq_.notify_one();
}

void MaintenanceWorker::stop() {
    if (stop_.exchange(true)) {
        return;
    }
    // Drop everything still queued, with the existing log message.
    MutationNode *dropped = head_.exchange(nullptr);
    std::size_t count = 0;
    for (const MutationNode *n = dropped; n != nullptr;
         n = n->next.load(std::memory_order_relaxed)) {
        ++count;
    }
    if (count > 0 || maintenance_requested_.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "MaintenanceWorker::stop: dropping %zu queued mutation(s)%s\n", count,
                     maintenance_requested_.load(std::memory_order_acquire)
                         ? " with pending maintenance"
                         : "");
    }
    free_list(dropped);
    wake_seq_.fetch_add(1, std::memory_order_release);
    wake_seq_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void MaintenanceWorker::free_list(MutationNode *head) {
    while (head != nullptr) {
        MutationNode *next = head->next.load(std::memory_order_relaxed);
        delete head;
        head = next;
    }
}

std::size_t MaintenanceWorker::drain_once() {
    std::lock_guard<std::mutex> tree_lock(mutation_mutex_);
    draining_.store(true, std::memory_order_release);
    // Lock-free pop of the whole queue; pushes build a LIFO stack, so reverse
    // it into FIFO order to preserve mutation order.
    MutationNode *stack = head_.exchange(nullptr, std::memory_order_acq_rel);
    const bool maintain_was_requested =
        maintenance_requested_.exchange(false, std::memory_order_acq_rel);
    MutationNode *fifo = nullptr;
    while (stack != nullptr) {
        MutationNode *next = stack->next.load(std::memory_order_relaxed);
        stack->next.store(fifo, std::memory_order_relaxed);
        fifo = stack;
        stack = next;
    }

    std::size_t drained = 0;
    for (const MutationNode *n = fifo; n != nullptr; n = n->next.load(std::memory_order_relaxed)) {
        ++drained;
    }

    std::size_t insert_applied = 0;
    bool build_applied = false;
    bool reset_applied = false;
    MutationNode *cur = fifo;
    while (cur != nullptr) {
        MutationNode *next = cur->next.load(std::memory_order_relaxed);
        Mutation &mutation = cur->mutation;
        if (std::holds_alternative<InsertMutation>(mutation)) {
            InsertMutation &insert = std::get<InsertMutation>(mutation);
            try {
                maintain::insert_leaf(tree_, embedder_, store_, insert.assertion);
                ++insert_applied;
            } catch (const std::exception &e) {
                std::fprintf(stderr, "maintenance worker: insert failed: %s\n", e.what());
            }
        } else if (std::holds_alternative<ResetMutation>(mutation)) {
            ResetMutation &reset = std::get<ResetMutation>(mutation);
            try {
                // Full guards at apply time (the reset handler enqueues after
                // only filesystem-safe checks): the read-only and WAL
                // journal-mode guards are db access and must run here, inside
                // the worker, while it owns the store connection. The archive
                // copy happens BEFORE any destructive step — on any refusal or
                // copy failure the reset mutation is aborted and logged.
                if (const std::optional<std::string> error =
                        require_read_write_store(store_, "reset")) {
                    throw std::runtime_error(*error);
                }
                if (reset.archive_path.has_value()) {
                    if (const std::optional<std::string> error =
                            archive_current_db(store_, *reset.archive_path, "reset")) {
                        throw std::runtime_error(*error);
                    }
                }
                store_.close();
                if (const std::optional<std::string> error =
                        store::remove_store_sidecars(store_, "MaintenanceWorker: reset")) {
                    throw std::runtime_error(*error);
                }
                std::error_code db_remove_ec;
                std::filesystem::remove(store_.db_path(), db_remove_ec);
                if (db_remove_ec) {
                    store_.reopen();
                    throw std::runtime_error("MaintenanceWorker: reset failed to remove db " +
                                             store_.db_path().string() + ": " +
                                             db_remove_ec.message());
                }
                store_.reopen();
                tree_ = core::Tree{};
                hierarchy_ = core::HierarchyState{};
                build_applied = false;
                reset_applied = true;
            } catch (const std::exception &e) {
                std::fprintf(stderr, "maintenance worker: reset failed: %s\n", e.what());
            }
        } else {
            BuildMutation &build = std::get<BuildMutation>(mutation);
            try {
                if (llm_ == nullptr) {
                    throw std::logic_error(
                        "MaintenanceWorker: build mutation requires a configured TargetLLM");
                }
                if (!tree_.empty()) {
                    throw std::logic_error(
                        "MaintenanceWorker: build mutation skipped — tree is not empty at apply "
                        "time");
                }
                std::vector<maintain::LeafInput> leaves;
                leaves.reserve(build.assertions.size());
                for (std::string &text : build.assertions) {
                    leaves.push_back(maintain::LeafInput{std::move(text)});
                }
                maintain::BuildOptions opts;
                opts.resolution = resolution_;
                opts.k_neighbors = k_neighbors_;
                opts.summarize.epsilon = epsilon_;
                opts.max_concurrency = max_concurrency_;
                maintain::BuildResult result =
                    maintain::build_tree(leaves, embedder_, *llm_, store_, opts);
                tree_ = std::move(result.tree);
                // Reload hierarchy after build (build_tree already persisted it).
                // `tree_` is the arena build_tree just wrote, so the stored ids
                // ARE its ids: SavedArena (the report for a load_tree image — a
                // LoadedTree claim — would also hold here, since the fresh arena
                // is dense, but the truthful statement is this one).
                try {
                    hierarchy_ =
                        store_.load_hierarchy_state(tree_, store::OracleIdSpace::SavedArena);
                } catch (const std::exception &e) {
                    std::fprintf(stderr, "MaintenanceWorker: reload hierarchy failed: %s\n",
                                 e.what());
                    hierarchy_ = core::HierarchyState{};
                } catch (...) {
                    std::fprintf(stderr, "MaintenanceWorker: reload hierarchy failed: unknown\n");
                    hierarchy_ = core::HierarchyState{};
                }
                build_applied = true;
            } catch (const std::exception &e) {
                std::fprintf(stderr, "maintenance worker: build failed: %s\n", e.what());
            }
        }
        delete cur;
        cur = next;
    }

    // Publishing a snapshot means deep-copying the whole arena (nodes, text,
    // embeddings, fidelity), so it happens only when the drain actually changed
    // the tree: an applied insert/build/reset, or a pass that rebuilt levels or
    // re-summarized nodes. A drain that only ran the maintenance clean skip
    // (levels_rebuilt == 0, nothing re-summarized) leaves the arena
    // byte-identical, and skipping the publish is safe because the previous
    // snapshot IS the current tree.
    bool mutated = insert_applied > 0 || build_applied || reset_applied;
    if (llm_ != nullptr && (insert_applied > 0 || build_applied || maintain_was_requested)) {
        try {
            maintain::MaintainOptions opts;
            opts.epsilon = epsilon_;
            opts.faithfulness_threshold = faithfulness_threshold_;
            opts.resolution = resolution_;
            opts.k_neighbors = k_neighbors_;
            opts.max_concurrency = max_concurrency_;
            // Use hierarchy-aware overload with atomic save
            const maintain::MaintainPassResult pass = maintain::run_maintenance_pass(
                tree_, embedder_, *llm_, store_, hierarchy_, calib_, opts);
            mutated = mutated || pass.levels_rebuilt > 0 || pass.nodes_re_summarized > 0;
        } catch (const std::exception &e) {
            // The pass threw mid-way: structural changes may already have landed
            // on the tree, so publish conservatively.
            mutated = true;
            std::fprintf(stderr, "maintenance worker: maintenance pass failed: %s\n", e.what());
        }
    }

    draining_.store(false, std::memory_order_release);
    if (mutated) {
        publish_snapshot();
    }
    return drained;
}

void MaintenanceWorker::publish_snapshot() {
    // Publish at the END of the drain, AFTER the maintenance pass and
    // persistence, so readers see a fully-consistent tree. Called only for a
    // drain that mutated the tree (see drain_once's `mutated`), including one
    // whose pass threw (structural changes still apply). A failed copy — a
    // bad_alloc on a large arena — logs and keeps the previous snapshot: a
    // publish failure must never escape run_loop and terminate the process.
    if (snapshot_ == nullptr) {
        return;
    }
    try {
        snapshot_->store(std::make_shared<const core::Tree>(tree_));
    } catch (const std::exception &e) {
        std::fprintf(stderr, "maintenance worker: snapshot publish failed: %s\n", e.what());
    }
}

void MaintenanceWorker::reload_hierarchy() {
    // Called after setr_switch replaced `tree_` with the NEW store's load_tree
    // result, so the oracle is read in the LoadedTree id space.
    try {
        hierarchy_ = store_.load_hierarchy_state(tree_, store::OracleIdSpace::LoadedTree);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "MaintenanceWorker: reload hierarchy failed: %s\n", e.what());
        hierarchy_ = core::HierarchyState{};
    } catch (...) {
        std::fprintf(stderr, "MaintenanceWorker: reload hierarchy failed: unknown\n");
        hierarchy_ = core::HierarchyState{};
    }
}

void MaintenanceWorker::start() {
    if (worker_.joinable()) {
        return;
    }
    worker_ = std::thread([this] { run_loop(); });
}

void MaintenanceWorker::run_loop() {
    while (true) {
        // Lock-free wait for work (no lost wakeups): block until the queue is
        // non-empty or a control flag is set. Producers push and bump wake_seq_
        // lock-free; std::atomic::wait guarantees the wake is not lost between
        // the value check and the block.
        std::uint64_t seen = wake_seq_.load(std::memory_order_acquire);
        while (!stop_.load(std::memory_order_acquire) &&
               !maintenance_requested_.load(std::memory_order_acquire) &&
               head_.load(std::memory_order_acquire) == nullptr) {
            wake_seq_.wait(seen, std::memory_order_acquire);
            seen = wake_seq_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        // Quiescence debounce: after the first wake, give the queue a window to
        // keep growing so a burst of mutations drains as one batch (one pop, one
        // maintenance pass) instead of one drain per mutation. The window is an
        // absolute deadline — notifies arriving within it do not extend it. It is
        // polled (std::atomic::wait has no timeout); stop() latency inside the
        // window is bounded by kDebouncePoll.
        const std::chrono::steady_clock::time_point deadline =
            std::chrono::steady_clock::now() + kQuiescenceWindow;
        while (!stop_.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(kDebouncePoll);
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        drain_once();
    }
}

}  // namespace setr::app
