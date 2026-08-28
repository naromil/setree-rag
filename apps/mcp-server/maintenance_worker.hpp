#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/tree.hpp"
#include "setr/maintain/hierarchy_state.hpp"
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::app {

struct InsertMutation {
    std::string assertion;
};
struct BuildMutation {
    std::vector<std::string> assertions;
};
struct ResetMutation {};
using Mutation = std::variant<InsertMutation, BuildMutation, ResetMutation>;

class MaintenanceWorker {
  public:
    MaintenanceWorker(core::Tree &tree, const core::Embedder &embedder,
                      const maintain::TargetLLM *llm, store::SqliteTreeStore &store,
                      core::Calibration &calib, float epsilon, int faithfulness_threshold,
                      std::size_t max_concurrency, std::mutex &tree_mutex, float resolution = 1.0F,
                      std::size_t k_neighbors = 32);
    ~MaintenanceWorker();

    void enqueue_insert(std::string assertion);
    void enqueue_build(std::vector<std::string> assertions);
    void enqueue_reset();
    void request_maintain();
    bool is_idle();
    void stop();
    std::size_t drain_once();
    void start();
    // Reload hierarchy_ from store after setr_switch replaces the underlying DB.
    // Lock contract: caller MUST hold tree_mutex_ for the entire switch; this
    // method is safe only while holding tree_mutex_. hierarchy_ is protected by
    // tree_mutex_ (written here, read under the same lock in the drain loop).
    // Called from mcp_server_tools with tree_mutex_ held.
    void reload_hierarchy();

  private:
    void run_loop();

    core::Tree &tree_;
    const core::Embedder &embedder_;
    const maintain::TargetLLM *llm_;
    store::SqliteTreeStore &store_;
    core::Calibration &calib_;
    float epsilon_;
    int faithfulness_threshold_;
    std::size_t max_concurrency_;
    std::mutex &tree_mutex_;
    float resolution_;
    std::size_t k_neighbors_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Mutation> queue_;
    bool maintenance_requested_{false};
    bool draining_{false};
    bool stop_{false};
    std::thread worker_;
    setr::maintain::HierarchyState hierarchy_;
};

}  // namespace setr::app
