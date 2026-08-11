#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace tree_rag::maintain {

// A lazily-spawned, fixed-capacity worker pool that executes per-batch jobs
// (Phase 2 concurrency slice; Phase 3 runs per-community LLM summarization
// jobs through it). One pool is constructed per build_tree call and lives
// across ALL levels of the build; the single build thread submits one batch
// of jobs per community per level.
//
// Thread-safety contract (single-submitter):
//   * Exactly ONE submitter thread calls run_batch(); concurrent run_batch
//     calls from multiple threads are NOT supported. Worker threads only
//     execute the submitted job function; they never call back into the API.
//   * The pool must not be destroyed while a batch is in flight. run_batch
//     returns only after the batch has fully drained, so destroying between
//     batches (and after the last batch) is safe.
//
// Worker lifecycle (reuse semantics):
//   * Workers are spawned LAZILY: a batch of N jobs runs on
//     min(max_workers, N) threads. New workers are created only when a batch
//     needs more than the current pool size; once created, a worker is reused
//     by every later batch and is destroyed (joined) only by the destructor.
//     A small batch therefore never spawns more threads than it has jobs, and
//     a large batch never spawns more than max_workers.
//   * The destructor joins all spawned workers and never leaves a detached
//     thread; destroying a pool that never ran a batch (or that has idle
//     workers) is a no-op and never hangs.
//
// run_batch semantics:
//   * Runs job_count jobs (indexed 0..job_count-1) concurrently on
//     min(max_workers, job_count) workers; each job receives its index.
//     run_batch returns only after every job has been resolved (executed to
//     completion or skipped). An empty batch (job_count == 0) is a no-op.
//   * Exceptions (first-exception semantics): if any started job throws, the
//     batch DRAINS — every job that already started runs to completion — then
//     run_batch rethrows the exception of the LOWEST job index via
//     std::rethrow_exception, preserving the original type and message.
//   * Stop flag: an internal atomic flag. Once set (automatically, by the
//     first job that throws), any job that has not yet passed the stop-check
//     may be skipped — a skipped job is counted as finished, never run; jobs
//     already past the stop-check finish normally. The flag is reset at the
//     start of every batch.
//
// Errors: the constructor throws std::invalid_argument if max_workers == 0 (a
// zero-capacity pool could never run a non-empty batch and would hang).
class ThreadPool final {
   public:
    explicit ThreadPool(std::size_t max_workers);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Runs `job_count` jobs on min(max_workers, job_count) workers;
    // job(index) is invoked once per index 0..job_count-1. See the class
    // comment for the drain / lowest-index-rethrow / stop-flag semantics.
    template <typename JobFn>
    void run_batch(std::size_t job_count, JobFn&& job) {
        run_batch_impl(job_count, std::forward<JobFn>(job));
    }

    // Number of live worker threads spawned so far. Monotonic: workers are
    // created lazily and never retired. Exposed for tests and introspection.
    std::size_t worker_count() const;

   private:
    void run_batch_impl(std::size_t job_count, std::function<void(std::size_t)> job);

    // Runs in each worker thread: consumes the current batch's jobs, then
    // waits on the condition variable until the next batch starts (epoch
    // change) or the pool is destroyed.
    void worker_main();

    // Marks one claimed job as resolved (ran or skipped) and notifies the
    // submitter once the batch is fully drained.
    void finish_one();

    std::size_t max_workers_;

    // Pre-allocated bad_alloc exception_ptr: the worker catch path must never
    // allocate (it runs under OOM), so the fallback for a failed
    // current_exception() capture is built once at construction.
    const std::exception_ptr oom_fallback_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;

    // Current-batch state — written by the submitter under mutex_ before the
    // epoch bump; read by workers only under mutex_ (wait predicate and the
    // per-claim re-sync), so every read/write is mutex-synchronized:
    std::function<void(std::size_t)> current_job_;
    std::size_t batch_size_{0};
    std::size_t jobs_finished_{0};
    std::size_t batch_epoch_{0};  // bumped per batch; workers wait for a change
    bool shutdown_{false};        // set once by the destructor, never reset

    std::vector<std::thread> workers_;  // guarded by mutex_

    // The next unclaimed job index of the current batch. Reset to 0 at batch
    // setup and advanced ONLY under mutex_: claims and the reset serialize on
    // the same lock, so a worker left over from a previous batch can never
    // consume the next batch's cursor (it re-adopts the newer epoch before
    // claiming). One mutex lock per job claim is fine — jobs are expensive,
    // claims are not.
    std::size_t next_job_{0};
    // Per-batch stop flag: once set, queued-but-not-started jobs are skipped.
    std::atomic<bool> stop_{false};
    // Per-index exceptions. Each element is written by exactly one worker and
    // read by the submitter only after the batch's drain wait (mutex-
    // synchronized), so element-wise writes need no extra locking.
    std::vector<std::exception_ptr> errors_;
};

}  // namespace tree_rag::maintain
