#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/hierarchy_state.hpp"
#include "setr/core/tree.hpp"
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
struct ResetMutation {
    // Optional archive destination, applied by the WORKER at apply time: the
    // archive copy reads the live db file, which only the worker may touch
    // while it owns the connection (the reset handler enqueues after only
    // filesystem-safe checks; nullopt = no archive).
    std::optional<std::string> archive_path;
};
using Mutation = std::variant<InsertMutation, BuildMutation, ResetMutation>;

class MaintenanceWorker {
  public:
    MaintenanceWorker(core::Tree &tree, const core::Embedder &embedder,
                      const maintain::TargetLLM *llm, store::SqliteTreeStore &store,
                      core::Calibration &calib, float epsilon, int faithfulness_threshold,
                      std::size_t max_concurrency, std::mutex &mutation_mutex,
                      float resolution = 1.0F, std::size_t k_neighbors = 32,
                      std::atomic<std::shared_ptr<const core::Tree>> *snapshot = nullptr);
    ~MaintenanceWorker();

    void enqueue_insert(std::string assertion);
    void enqueue_build(std::vector<std::string> assertions);
    void enqueue_reset(std::optional<std::string> archive_path = std::nullopt);
    void request_maintain();
    bool is_idle();
    void stop();
    std::size_t drain_once();
    void start();
    // Reload hierarchy_ from store after setr_switch replaces the underlying DB.
    // Lock contract: caller MUST hold mutation_mutex_ for the entire switch;
    // this method is safe only while holding mutation_mutex_. hierarchy_ is
    // protected by mutation_mutex_ (written here, read under the same lock in
    // the drain loop). Called from engine_ops.cpp's op_setr_switch with
    // mutation_mutex_ held.
    void reload_hierarchy();

  private:
    // One intrusive node of the lock-free MPSC mutation queue (Treiber-stack
    // shape): producers CAS-push onto the atomic head, the worker CAS-pops the
    // whole list and reverses it into FIFO order. Nodes are heap-allocated by
    // enqueue and freed by the single consumer (drain_once / stop).
    struct MutationNode {
        Mutation mutation;
        std::atomic<MutationNode *> next{nullptr};
    };

    void run_loop();
    void push_mutation(Mutation &&mutation);
    void publish_snapshot();
    static void free_list(MutationNode *head);

    core::Tree &tree_;
    const core::Embedder &embedder_;
    const maintain::TargetLLM *llm_;
    store::SqliteTreeStore &store_;
    core::Calibration &calib_;
    float epsilon_;
    int faithfulness_threshold_;
    std::size_t max_concurrency_;
    // The WRITER-ONLY mutex: excludes the worker's drain from the setr_switch
    // handler and the no-worker test seams. Readers never take it — they serve
    // snapshot_ (below), the published const tree. Held for the WHOLE drain.
    std::mutex &mutation_mutex_;
    float resolution_;
    std::size_t k_neighbors_;
    // The published read-only tree snapshot the tool handlers serve lock-free:
    // an atomic shared_ptr, republished by the worker at the end of a drain that
    // MUTATED the tree (an insert/build/reset, or a pass that rebuilt levels or
    // re-summarized nodes) — a drain that changed nothing leaves the previous
    // snapshot in place, which is still the current tree. null when no reader
    // wiring exists (tests) — publishing is skipped then.
    std::atomic<std::shared_ptr<const core::Tree>> *snapshot_;
    // Lock-free MPSC mutation queue (single consumer = the worker thread).
    std::atomic<MutationNode *> head_{nullptr};
    // Monotonic wakeup generation: bumped (and notify_one'd) by every enqueue,
    // request_maintain, and stop, so run_loop's std::atomic::wait can block on
    // a SINGLE atomic and can never lose a wakeup between its value check and
    // its block (a condition_variable with a lock-free producer side could).
    std::atomic<std::uint64_t> wake_seq_{0};
    std::atomic<bool> maintenance_requested_{false};
    std::atomic<bool> draining_{false};
    std::atomic<bool> stop_{false};
    std::thread worker_;
    setr::core::HierarchyState hierarchy_;
};

}  // namespace setr::app
