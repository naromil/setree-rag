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
#include "setr/maintain/maintenance_pass.hpp"
#include "setr/maintain/target_llm.hpp"
#include "setr/store/sqlite_tree_store.hpp"

namespace setr::app {

// A queued tree mutation. The worker is the SOLE writer to the tree, so the
// server thread only ever enqueues these and never mutates the tree directly.
// A std::variant makes illegal states unrepresentable: an Insert carries exactly
// one assertion, a Build exactly a vector of assertions — there is no way to
// construct a mutation that mixes or omits them.
struct InsertMutation {
    std::string assertion;
};
struct BuildMutation {
    std::vector<std::string> assertions;
};
// A reset: close the store, delete the db file (sidecars first), reopen a fresh
// empty store, and replace the tree with the empty arena. Carries no payload —
// the reset is a pure destructive action.
struct ResetMutation {};
using Mutation = std::variant<InsertMutation, BuildMutation, ResetMutation>;

// The in-process maintenance worker (host wiring, phase 1): a thread-safe
// queue + drain-loop worker thread that applies tree mutations and runs a
// maintenance pass asynchronously after them. The worker owns the tree's write
// path — the server thread enqueues mutations and never touches the tree.
//
// The worker holds references to the tree, embedder, store, and calibration it
// was constructed with, plus a pointer to the Target LLM. The LLM pointer may
// be null (no --llm-base-url): in that case mutations still apply but a
// maintenance pass never runs (build_tree and run_maintenance_pass both need
// the LLM).
//
// Threading model: enqueue_* / request_maintain are thread-safe and
// non-blocking (push under the mutex + notify). The worker thread (started by
// start()) waits on the condition variable, then drains the whole queue and
// runs one maintenance pass. stop() is idempotent and joins the thread.
//
// Shared-state mutex: the worker and the server thread both guard `tree` +
// `calib` with the SAME `tree_mutex` (passed in). The worker holds it for the
// WHOLE drain_once() (apply mutations + pass); the tool handlers lock it
// briefly around their reads/writes. The queue mutex and tree_mutex are
// DIFFERENT mutexes: drain_once() locks tree_mutex_ first, then drains the
// queue under the queue mutex and releases it before applying mutations, so the
// two are never held in a deadlock-prone order (enqueue paths hold only the
// queue mutex).
//
// Apply-time failure policy: the worker thread is the sole writer to the tree,
// so a throw escaping it would std::terminate the whole server. Every mutation
// application in drain_once() is therefore wrapped in its own try/catch: a
// failed mutation is DROPPED (never retried — a persistent failure would loop
// forever) with a stderr log, and the drain continues to the next queued
// mutation. A failed maintenance pass is likewise logged and skipped. The
// worker thread always survives. `max_concurrency` is plumbed into the build's
// BuildOptions (0 = auto, 1 = serial determinism oracle / rate-limit cap).
class MaintenanceWorker {
  public:
    MaintenanceWorker(core::Tree &tree, const core::Embedder &embedder,
                      const maintain::TargetLLM *llm, store::SqliteTreeStore &store,
                      core::Calibration &calib, float epsilon, int faithfulness_threshold,
                      std::size_t max_concurrency, std::mutex &tree_mutex);
    ~MaintenanceWorker();  // calls stop() + join() if running

    // Enqueue a mutation (thread-safe, non-blocking). Returns immediately.
    void enqueue_insert(std::string assertion);
    void enqueue_build(std::vector<std::string> assertions);
    void enqueue_reset();
    // Request a maintenance pass even if the queue is empty (thread-safe).
    void request_maintain();
    // True when the worker has no queued mutations and is not mid-drain
    // (thread-safe). setr_switch uses this to refuse a hot-switch while the
    // worker is busy.
    bool is_idle();
    // Stop the worker thread (idempotent). Call before destruction.
    void stop();

    // Testable seam: apply the whole current queue (drain), then run one
    // maintenance pass if an LLM is configured AND (an INSERT was applied OR a
    // pass was requested). A build alone never triggers a pass (a fresh tree is
    // healthy). Returns the number of mutations dequeued. This is the body the
    // worker thread runs; tests call it directly.
    std::size_t drain_once();

    // Start the worker thread (idempotent). The thread loop waits on the
    // condition variable, then drains and re-checks (the maintenance_requested_
    // flag IS the drain loop — drain_once may have been re-requested).
    void start();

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
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Mutation> queue_;
    bool maintenance_requested_{false};
    bool draining_{false};
    bool stop_{false};
    std::thread worker_;
};

}  // namespace setr::app
