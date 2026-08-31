#include "maintenance_worker.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "setr/maintain/build_tree.hpp"
#include "setr/maintain/insert_leaf.hpp"
#include "setr/store/store_helpers.hpp"

namespace {
constexpr auto kQuiescenceWindow = std::chrono::milliseconds(500);
}  // namespace

namespace setr::app {

MaintenanceWorker::MaintenanceWorker(core::Tree &tree, const core::Embedder &embedder,
                                     const maintain::TargetLLM *llm, store::SqliteTreeStore &store,
                                     core::Calibration &calib, float epsilon,
                                     int faithfulness_threshold, std::size_t max_concurrency,
                                     std::mutex &tree_mutex, float resolution,
                                     std::size_t k_neighbors)
    : tree_(tree), embedder_(embedder), llm_(llm), store_(store), calib_(calib), epsilon_(epsilon),
      faithfulness_threshold_(faithfulness_threshold), max_concurrency_(max_concurrency),
      tree_mutex_(tree_mutex), resolution_(resolution), k_neighbors_(k_neighbors) {
    // Startup single-threaded, no lock needed; drain_once holds tree_mutex_ for whole drain.
    try {
        hierarchy_ = store_.load_hierarchy_state();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "MaintenanceWorker: failed to load hierarchy: %s\n", e.what());
        hierarchy_ = core::HierarchyState{};
    }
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
    return queue_.empty() && !draining_ && !maintenance_requested_;
}

void MaintenanceWorker::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) {
            return;
        }
        if (!queue_.empty() || maintenance_requested_) {
            std::fprintf(stderr, "MaintenanceWorker::stop: dropping %zu queued mutation(s)%s\n",
                         queue_.size(), maintenance_requested_ ? " with pending maintenance" : "");
        }
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::size_t MaintenanceWorker::drain_once() {
    std::lock_guard<std::mutex> tree_lock(tree_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        draining_ = true;
    }
    std::deque<Mutation> drained;
    bool maintain_was_requested = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        drained.swap(queue_);
        maintain_was_requested = maintenance_requested_;
        maintenance_requested_ = false;
    }

    std::size_t insert_applied = 0;
    bool build_applied = false;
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
            try {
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
            } catch (const std::exception &e) {
                std::fprintf(stderr, "maintenance worker: reset failed: %s\n", e.what());
            }
            continue;
        }
        BuildMutation &build = std::get<BuildMutation>(mutation);
        try {
            if (llm_ == nullptr) {
                throw std::logic_error(
                    "MaintenanceWorker: build mutation requires a configured TargetLLM");
            }
            if (!tree_.empty()) {
                throw std::logic_error(
                    "MaintenanceWorker: build mutation skipped — tree is not empty at apply time");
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
            // Reload hierarchy after build (build_tree already persisted it)
            try {
                hierarchy_ = store_.load_hierarchy_state();
            } catch (const std::exception &e) {
                std::fprintf(stderr, "MaintenanceWorker: reload hierarchy failed: %s\n", e.what());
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

    if (llm_ != nullptr && (insert_applied > 0 || build_applied || maintain_was_requested)) {
        try {
            maintain::MaintainOptions opts;
            opts.epsilon = epsilon_;
            opts.faithfulness_threshold = faithfulness_threshold_;
            opts.resolution = resolution_;
            opts.k_neighbors = k_neighbors_;
            // Use hierarchy-aware overload with atomic save
            maintain::run_maintenance_pass(tree_, embedder_, *llm_, store_, hierarchy_, calib_,
                                           opts);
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

void MaintenanceWorker::reload_hierarchy() {
    try {
        hierarchy_ = store_.load_hierarchy_state();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "MaintenanceWorker: reload hierarchy failed: %s\n", e.what());
        hierarchy_ = core::HierarchyState{};
    } catch (...) {
        std::fprintf(stderr, "MaintenanceWorker: reload hierarchy failed: unknown\n");
        hierarchy_ = core::HierarchyState{};
    }
}

void MaintenanceWorker::start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (worker_.joinable()) {
        return;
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
        // Quiescence debounce: after the first wake, give the queue a window to
        // keep growing so a burst of mutations drains as one batch (one swap, one
        // maintenance pass) instead of one drain per mutation. wait_for uses an
        // absolute deadline, so notifies arriving within the window do not extend it.
        cv_.wait_for(lock, kQuiescenceWindow, [this] { return stop_; });
        if (stop_) {
            return;
        }
        lock.unlock();
        drain_once();
        lock.lock();
    }
}

}  // namespace setr::app
