#include "maintenance_worker.hpp"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/insert_leaf.hpp"

namespace setr::app {

MaintenanceWorker::MaintenanceWorker(core::Tree &tree, const core::Embedder &embedder,
                                     const maintain::TargetLLM *llm, store::SqliteTreeStore &store,
                                     core::Calibration &calib, float alpha_1,
                                     std::size_t max_concurrency, std::mutex &tree_mutex)
    : tree_(tree), embedder_(embedder), llm_(llm), store_(store), calib_(calib), alpha_1_(alpha_1),
      max_concurrency_(max_concurrency), tree_mutex_(tree_mutex) {
}

MaintenanceWorker::~MaintenanceWorker() {
    stop();
}

void MaintenanceWorker::enqueue_insert(std::string assertion) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(InsertMutation{std::move(assertion)});
    }
    cv_.notify_one();
}

void MaintenanceWorker::enqueue_build(std::vector<std::string> assertions) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(BuildMutation{std::move(assertions)});
    }
    cv_.notify_one();
}

void MaintenanceWorker::enqueue_reset() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(ResetMutation{});
    }
    cv_.notify_one();
}

void MaintenanceWorker::request_maintain() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        maintenance_requested_ = true;
    }
    cv_.notify_one();
}

bool MaintenanceWorker::is_idle() {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.empty() && !draining_;
}

void MaintenanceWorker::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) {
            return;  // idempotent: a second stop is a no-op
        }
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::size_t MaintenanceWorker::drain_once() {
    // Hold the shared tree mutex for the WHOLE drain: the worker is the sole
    // writer to the tree, and the server thread's handlers lock the same mutex
    // around their reads/writes, so `tree` + `calib` stay consistent for the
    // entire drain (apply mutations + pass).
    std::lock_guard<std::mutex> tree_lock(tree_mutex_);

    // Mark the worker as draining so setr_switch's is_idle() can refuse a
    // hot-switch mid-drain (the tree mutex already blocks a concurrent drain,
    // but the flag makes the busy state explicit and race-free).
    {
        std::lock_guard<std::mutex> lock(mutex_);
        draining_ = true;
    }

    // Drain the whole queue and snapshot the maintenance request under the QUEUE
    // mutex, then apply every mutation OUTSIDE the queue lock (the mutations are
    // long-running and must not block enqueuers). The tree mutex is held for the
    // whole drain, so the tree/calib are consistent throughout.
    std::deque<Mutation> drained;
    bool maintain_was_requested = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        drained.swap(queue_);
        maintain_was_requested = maintenance_requested_;
        maintenance_requested_ = false;
    }

    // Track INSERT-applied separately from builds: a build alone must NOT
    // trigger a maintenance pass (a fresh tree is healthy), so the pass gate
    // keys on inserts applied, not on any mutation. Each mutation application
    // is isolated in its own try/catch: a failed mutation is DROPPED (never
    // retried — a persistent failure would loop forever) with a stderr log, and
    // the drain continues to the next queued mutation. A failed insert does not
    // increment insert_applied, so it never counts toward the pass gate.
    std::size_t insert_applied = 0;
    for (Mutation &mutation : drained) {
        if (std::holds_alternative<InsertMutation>(mutation)) {
            InsertMutation &insert = std::get<InsertMutation>(mutation);
            try {
                maintain::insert_leaf(tree_, embedder_, store_, insert.assertion);
                ++insert_applied;
            } catch (const std::exception &e) {
                std::fprintf(stderr, "maintenance worker: insert failed: %s\n", e.what());
            }
            continue;
        }
        if (std::holds_alternative<ResetMutation>(mutation)) {
            // Destructive reset, mirroring the reset tool handler's sequence:
            // close, remove the sidecars FIRST and the db LAST (so any real
            // failure leaves the old db intact for reopen), then reopen a fresh
            // empty store and replace the tree with the empty arena. The worker
            // holds tree_mutex_ for the whole drain, so no reader observes a
            // half-reset state. The common baseline reload below picks up the
            // fresh store's (1.0, 1.0) defaults.
            try {
                store_.close();
                for (const std::string_view suffix : {"-wal", "-shm", "-journal"}) {
                    std::error_code remove_ec;
                    std::filesystem::remove(store_.db_path().string() + std::string(suffix),
                                            remove_ec);
                    if (remove_ec) {
                        store_.reopen();
                        throw std::runtime_error(
                            "MaintenanceWorker: reset failed to remove sidecar " +
                            store_.db_path().string() + std::string(suffix) + ": " +
                            remove_ec.message());
                    }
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
            } catch (const std::exception &e) {
                std::fprintf(stderr, "maintenance worker: reset failed: %s\n", e.what());
            }
            continue;
        }
        // BuildMutation: build_tree needs the LLM; a Build mutation with no LLM
        // configured is an illegal state (fail fast, never a null deref).
        BuildMutation &build = std::get<BuildMutation>(mutation);
        try {
            if (llm_ == nullptr) {
                throw std::logic_error(
                    "MaintenanceWorker: build mutation requires a configured TargetLLM");
            }
            std::vector<maintain::LeafInput> leaves;
            leaves.reserve(build.assertions.size());
            for (std::string &text : build.assertions) {
                leaves.push_back(maintain::LeafInput{std::move(text)});
            }
            maintain::BuildOptions opts;
            // Wire the maintenance epsilon (α₁ · fidelity_baseline) into the build's
            // summarizer, matching the build tool's calibration wiring, and plumb
            // max_concurrency (0 = auto, 1 = serial determinism oracle / rate-limit
            // cap) into the build's concurrency, matching the build tool handler.
            opts.summarize.epsilon = alpha_1_ * calib_.fidelity_baseline;
            opts.max_concurrency = max_concurrency_;
            maintain::BuildResult result =
                maintain::build_tree(leaves, embedder_, *llm_, store_, opts);
            // Adopt the built arena (ids stable, so result.root stays valid), exactly
            // as the build tool handler does.
            tree_ = std::move(result.tree);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "maintenance worker: build failed: %s\n", e.what());
        }
    }

    // Reload the baselines from the store into calib_ after the mutations so
    // retrieve serves the stored calibration (mirrors the tool handlers'
    // reload). Baselines persist only after builds and component rebuilds, so
    // an insert-only reload reads back the same value.
    const auto [loss_baseline, fidelity_baseline] = store_.load_calibration_baselines();
    calib_.loss_baseline = loss_baseline;
    calib_.fidelity_baseline = fidelity_baseline;

    // One maintenance pass after the drain iff an LLM is configured AND there
    // was something to do (an INSERT applied or a pass explicitly requested). A
    // build alone never triggers a pass. The MaintainOptions are rebuilt per
    // drain from the CURRENT calib_ (ε = α₁ · fidelity_baseline), not frozen at
    // construction.
    if (llm_ != nullptr && (insert_applied > 0 || maintain_was_requested)) {
        try {
            maintain::MaintainOptions opts;
            opts.epsilon = alpha_1_ * calib_.fidelity_baseline;
            maintain::run_maintenance_pass(tree_, embedder_, *llm_, store_, calib_, opts);
            // Reload the baselines the pass persisted (only a component rebuild writes
            // them) so retrieve serves the stored calibration.
            const auto [pass_loss, pass_fid] = store_.load_calibration_baselines();
            calib_.loss_baseline = pass_loss;
            calib_.fidelity_baseline = pass_fid;
        } catch (const std::exception &e) {
            std::fprintf(stderr, "maintenance worker: maintenance pass failed: %s\n", e.what());
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        draining_ = false;
    }
    return drained.size();
}

void MaintenanceWorker::start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (worker_.joinable()) {
        return;  // idempotent: already running
    }
    worker_ = std::thread([this] { run_loop(); });
}

void MaintenanceWorker::run_loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        cv_.wait(lock, [this] { return stop_ || maintenance_requested_ || !queue_.empty(); });
        if (stop_) {
            return;
        }
        maintenance_requested_ = false;
        lock.unlock();
        drain_once();
        lock.lock();
    }
}

}  // namespace setr::app
