// ThreadPool — the lazily-spawned worker pool for per-community batch jobs
// (Phase 2 concurrency slice; Phase 3 runs LLM summarization jobs through it).
//
// One pool is constructed per build_tree call and reused across all levels.
// Batch-boundary safety: the submitter resets the dispatch cursor and bumps
// batch_epoch_ under the mutex, and workers claim their job indices UNDER THE
// SAME MUTEX, re-syncing their epoch snapshot on every claim. A worker that is
// still inside its claim loop when the next batch starts therefore re-adopts
// the newer batch before claiming again — it can never consume the next
// batch's cursor with a stale count, run jobs the batch never asked for, or
// push the finished-counter past the batch size (all of which would deadlock
// or over-fire jobs). The epoch change is what wakes idle workers for the next
// batch (not batch completion), so the classic "worker waits forever on an
// empty queue" bug cannot occur either.
//
// Spawn ordering: workers are spawned BEFORE the batch state is published
// (both under the mutex). A spawn failure therefore leaves no batch in flight —
// the workers created so far just block on the epoch wait like any idle
// worker — so run_batch's "returns only after drain" contract holds even when
// std::thread's constructor or the worker vector throws mid-spawn.
//
// Exception path: the first job that throws records its exception at its own
// index in errors_ and sets the stop flag; the batch still drains (started
// jobs run to completion; queued-but-not-started jobs are claimed but
// skipped), and the submitter rethrows the LOWEST-index exception after the
// drain.

#include "tree_rag/maintain/thread_pool.hpp"

#include <algorithm>
#include <new>
#include <stdexcept>
#include <utility>

namespace tree_rag::maintain {

ThreadPool::ThreadPool(std::size_t max_workers)
    : max_workers_(max_workers),
      oom_fallback_(std::make_exception_ptr(std::bad_alloc())) {
    if (max_workers_ == 0) {
        throw std::invalid_argument(
            "ThreadPool: max_workers must be >= 1 (a zero-capacity pool could "
            "never run a non-empty batch and would hang)");
    }
}

ThreadPool::~ThreadPool() {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        shutdown_ = true;
    }
    cv_.notify_all();
    for (std::thread& worker : workers_) {
        worker.join();
    }
}

std::size_t ThreadPool::worker_count() const {
    std::unique_lock<std::mutex> lock(mutex_);
    return workers_.size();
}

void ThreadPool::run_batch_impl(std::size_t job_count,
                                std::function<void(std::size_t)> job) {
    if (job_count == 0) {
        return;  // An empty batch is a no-op: nothing to run, nothing to spawn.
    }

    {
        std::unique_lock<std::mutex> lock(mutex_);
        // Pre-size the error slots BEFORE spawning (spawn-first ordering): the
        // only two throwing operations in this section — this assign and the
        // thread spawns below — both run while NO batch state is published, so
        // a failure in either propagates cleanly with no batch in flight.
        errors_.assign(job_count, std::exception_ptr{});

        // Spawn lazily, and BEFORE publishing the batch: workers spawned now
        // (under the mutex, with the OLD epoch current) simply block on
        // cv_.wait until the epoch bump below. A spawn that throws
        // std::system_error (std::thread ctor) or bad_alloc (worker-vector
        // reallocation) releases the mutex via RAII with the batch NOT yet
        // published, so the workers already created just idle, run_batch
        // propagates cleanly, and the "returns only after drain" contract
        // holds.
        const std::size_t wanted = std::min(max_workers_, job_count);
        while (workers_.size() < wanted) {
            workers_.emplace_back(&ThreadPool::worker_main, this);
        }

        // Publish the batch state. This section is exception-free — the
        // std::function move-assign is noexcept and the rest are plain
        // stores — so once the workers are up the batch can never be left in
        // flight.
        current_job_ = std::move(job);
        batch_size_ = job_count;
        next_job_ = 0;
        stop_.store(false, std::memory_order_relaxed);
        jobs_finished_ = 0;
        ++batch_epoch_;
    }
    cv_.notify_all();  // wake every idle worker (old and new) for the new epoch

    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return jobs_finished_ == batch_size_; });

    // First-exception semantics: rethrow the LOWEST-index error, preserving
    // its original type and message via std::rethrow_exception.
    for (std::size_t index = 0; index < job_count; ++index) {
        if (errors_[index] != nullptr) {
            std::rethrow_exception(errors_[index]);
        }
    }
}

void ThreadPool::worker_main() {
    std::size_t my_epoch = 0;
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        // Sleep until a new batch starts (epoch bump) or the pool is destroyed.
        cv_.wait(lock, [&] { return shutdown_ || batch_epoch_ != my_epoch; });
        if (shutdown_) {
            return;
        }
        my_epoch = batch_epoch_;

        // Claim-and-run. Claims happen UNDER the mutex with a fresh epoch
        // snapshot, so a worker left over from a previous batch re-adopts the
        // current batch before claiming and can never over-consume its cursor
        // (see the file comment). Jobs run outside the lock.
        for (;;) {
            if (batch_epoch_ != my_epoch) {
                my_epoch = batch_epoch_;  // a newer batch started: adopt it
            }
            const std::size_t index = next_job_++;
            if (index >= batch_size_) {
                break;  // current batch fully claimed; wait for the next
            }
            lock.unlock();
            if (stop_.load(std::memory_order_relaxed)) {
                finish_one();  // queued-but-not-started: skipped, never run
            } else {
                try {
                    current_job_(index);
                } catch (...) {
                    // current_exception() is noexcept but may return NULL when
                    // capturing the in-flight exception needs an allocation
                    // that fails; a null would read as "no error" and the
                    // batch would drain as a SUCCESS. Fail loud instead: fall
                    // back to the pre-allocated bad_alloc (this path never
                    // allocates), so the submitter always rethrows something.
                    std::exception_ptr error = std::current_exception();
                    errors_[index] = error ? error : oom_fallback_;
                    stop_.store(true, std::memory_order_relaxed);  // skip the rest
                }
                finish_one();
            }
            lock.lock();
        }
    }
}

void ThreadPool::finish_one() {
    std::unique_lock<std::mutex> lock(mutex_);
    ++jobs_finished_;
    if (jobs_finished_ == batch_size_) {
        cv_.notify_all();  // the batch drained: wake the submitter
    }
}

}  // namespace tree_rag::maintain
