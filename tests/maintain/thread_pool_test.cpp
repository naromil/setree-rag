// ThreadPool tests (Phase 2 concurrency slice, task 2.1) — the lazily-spawned
// worker pool (libs/maintain): lazy spawn up to the batch size, worker reuse
// across batches, drain + lowest-index rethrow on the first exception,
// stop-flag skipping of queued-but-not-started jobs, and join-on-destroy.
// Uses the zero-dependency CHECK harness (mirrors the other maintain tests).
//
// Flakiness policy: interleaving is forced with tiny sleeps (1-5ms) and atomic
// counters/barriers; NO assertion depends on wall-clock timing. Where the
// behavior under test depends on which jobs start before a failure, the jobs
// rendezvous on an atomic started-counter first, so the outcome is
// deterministic on any machine (including 1 vCPU).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tree_rag/maintain/thread_pool.hpp"

namespace maintain = tree_rag::maintain;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            ++g_failures;                                                               \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                    \
        }                                                                               \
    } while (0)

// Spins (yielding) until `started` reaches `need`. Jobs rendezvous here before
// the failure fires, so the assertions can rely on ALL first-claimed jobs
// having started (and none finished) before any stop flag is set.
void rendezvous(const std::atomic<int>& started, int need) {
    while (started.load(std::memory_order_relaxed) < need) {
        std::this_thread::yield();
    }
}

// -----------------------------------------------------------------------------------
// (1) run-once + genuine concurrency: 100 jobs over 8 workers — every slot hit
// exactly once, and an atomic max-in-flight counter proves jobs overlapped.
// -----------------------------------------------------------------------------------
void run_exactly_once_and_concurrent() {
    constexpr std::size_t kJobs = 100;
    maintain::ThreadPool pool(8);
    std::vector<int> runs(kJobs, 0);
    std::atomic<int> in_flight{0};
    std::atomic<int> max_in_flight{0};

    pool.run_batch(kJobs, [&](std::size_t index) {
        ++runs[index];
        const int now = ++in_flight;
        int observed = max_in_flight.load(std::memory_order_relaxed);
        while (observed < now &&
               !max_in_flight.compare_exchange_weak(observed, now,
                                                    std::memory_order_relaxed)) {
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        --in_flight;
    });

    bool all_once = true;
    for (std::size_t i = 0; i < kJobs; ++i) {
        if (runs[i] != 1) {
            all_once = false;
        }
    }
    CHECK(all_once, "every job ran exactly once", "run-once");
    CHECK(max_in_flight.load() > 1,
          "jobs ran genuinely concurrently (max in flight > 1)", "concurrency");
}

// -----------------------------------------------------------------------------------
// (2) worker reuse: a 3-job batch must not spawn 256 threads; later batches
// grow the pool only up to their own size, and a smaller batch neither spawns
// nor shrinks.
// -----------------------------------------------------------------------------------
void run_worker_reuse() {
    maintain::ThreadPool pool(256);

    pool.run_batch(3, [](std::size_t) {});
    CHECK(pool.worker_count() == 3,
          "a 3-job batch spawns exactly 3 workers (lazy spawn, not 256)",
          "lazy-spawn");

    std::vector<int> hits(8, 0);
    for (int batch = 0; batch < 3; ++batch) {
        pool.run_batch(8, [&](std::size_t index) { ++hits[index]; });
        CHECK(pool.worker_count() == 8,
              "a batch of 8 keeps exactly 8 workers (reuse, no regrowth)",
              "reuse-grow");
    }
    bool all_three = true;
    for (int slot : hits) {
        if (slot != 3) {
            all_three = false;
        }
    }
    CHECK(all_three, "all 8 slots hit once per batch across 3 batches",
          "reuse-results");

    pool.run_batch(2, [](std::size_t) {});
    CHECK(pool.worker_count() == 8,
          "a smaller batch neither spawns new nor retires existing workers",
          "reuse-stable");
}

// -----------------------------------------------------------------------------------
// (3) first-exception semantics: jobs 3 and 7 both throw (different types);
// run_batch must rethrow the LOWEST index (3) with its ORIGINAL type and
// message. (invalid_argument is not a runtime_error, so the type check alone
// proves index 3 was chosen.)
// -----------------------------------------------------------------------------------
void run_lowest_index_rethrow() {
    maintain::ThreadPool pool(8);
    bool correct_rethrow = false;

    try {
        pool.run_batch(10, [](std::size_t index) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            if (index == 3) {
                throw std::runtime_error("boom-3");
            }
            if (index == 7) {
                throw std::invalid_argument("boom-7");
            }
        });
    } catch (const std::runtime_error& error) {
        correct_rethrow = std::string(error.what()) == "boom-3";
    } catch (...) {
        correct_rethrow = false;  // wrong type: a non-lowest error was rethrown
    }
    CHECK(correct_rethrow,
          "the LOWEST throwing index (3) is rethrown with type and message "
          "intact",
          "lowest-idx");
}

// -----------------------------------------------------------------------------------
// (4) drain semantics: job 2 throws after the rendezvous; jobs 1 and 4 (already
// started) run to completion; jobs 8..49 (queued after the stop flag) never
// run.
// -----------------------------------------------------------------------------------
void run_drain_semantics() {
    constexpr std::size_t kJobs = 50;
    constexpr int kWorkers = 8;
    maintain::ThreadPool pool(kWorkers);
    std::vector<int> ran(kJobs, 0);
    std::atomic<int> started{0};
    bool caught_fail_2 = false;

    try {
        pool.run_batch(kJobs, [&](std::size_t index) {
            ++started;
            rendezvous(started, kWorkers);  // all 8 first jobs are now running
            if (index == 2) {
                throw std::runtime_error("fail-2");  // sets the stop flag
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            ran[index] = 1;  // recorded AFTER the sleep: proves drain
        });
    } catch (const std::runtime_error& error) {
        caught_fail_2 = std::string(error.what()) == "fail-2";
    }
    CHECK(caught_fail_2, "the drained batch rethrows its first failure",
          "drain-throw");
    CHECK(started.load() == kWorkers,
          "exactly the 8 first-claimed jobs started (none after the failure)",
          "drain-started");
    CHECK(ran[1] == 1 && ran[4] == 1,
          "already-started jobs 1 and 4 ran to completion (drain)", "drain-run");
    bool tail_clean = true;
    for (std::size_t i = kWorkers; i < kJobs; ++i) {
        if (ran[i] != 0) {
            tail_clean = false;
        }
    }
    CHECK(tail_clean,
          "jobs queued after the failure were skipped (stop flag), slots "
          "untouched",
          "drain-skip");
}

// -----------------------------------------------------------------------------------
// (5) stop-flag skip: job 0 fails fast after the rendezvous; every later job in
// the large batch is queued-but-not-started, so none of their slots may be set.
// -----------------------------------------------------------------------------------
void run_stop_flag_skip() {
    constexpr std::size_t kJobs = 100;
    constexpr int kWorkers = 8;
    maintain::ThreadPool pool(kWorkers);
    std::vector<int> ran(kJobs, 0);
    std::atomic<int> started{0};
    bool caught_first_fail = false;

    try {
        pool.run_batch(kJobs, [&](std::size_t index) {
            ++started;
            rendezvous(started, kWorkers);  // all 8 first jobs are now running
            if (index == 0) {
                throw std::runtime_error("first-fail");  // sets the stop flag
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            ran[index] = 1;
        });
    } catch (const std::runtime_error& error) {
        caught_first_fail = std::string(error.what()) == "first-fail";
    }
    CHECK(caught_first_fail, "the first failure is rethrown", "stop-throw");
    CHECK(started.load() == kWorkers,
          "exactly the 8 first-claimed jobs started (one per worker)",
          "stop-started");
    bool tail_clean = true;
    for (std::size_t i = kWorkers; i < kJobs; ++i) {
        if (ran[i] != 0) {
            tail_clean = false;
        }
    }
    CHECK(tail_clean,
          "queued-but-not-started jobs were skipped once the stop flag was set",
          "stop-skip");
}

// -----------------------------------------------------------------------------------
// (6) destructor joins: a pool with live workers, a pool that never ran a
// batch, and an empty batch — destruction must never crash or hang, and an
// empty batch must not spawn workers.
// -----------------------------------------------------------------------------------
void run_destructor_joins() {
    // Destroy a pool whose workers are alive (spawned, then idle after a batch
    // that finished): the destructor joins them — no crash, no hang.
    {
        maintain::ThreadPool pool(4);
        pool.run_batch(4, [](std::size_t index) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            (void)index;
        });
    }

    // Destroy a pool that never ran a batch: no workers were ever spawned, so
    // destruction is a no-op.
    {
        maintain::ThreadPool pool(4);
    }

    // An empty batch is a no-op: it spawns nothing and returns immediately.
    {
        maintain::ThreadPool pool(4);
        pool.run_batch(0, [](std::size_t) {});
        CHECK(pool.worker_count() == 0,
              "an empty batch spawns no workers and returns immediately",
              "empty-batch");
    }
    CHECK(true, "destructor joins spawned workers and tolerates empty pools",
          "dtor");
}

// -----------------------------------------------------------------------------------
// (7) the rethrow preserves the ORIGINAL exception message (contains check).
// -----------------------------------------------------------------------------------
void run_exception_message_preserved() {
    maintain::ThreadPool pool(2);
    bool message_preserved = false;

    try {
        pool.run_batch(3, [](std::size_t index) {
            if (index == 1) {
                throw std::logic_error("custom-boom-1");
            }
        });
    } catch (const std::logic_error& error) {
        message_preserved =
            std::string(error.what()).find("custom-boom-1") != std::string::npos;
    } catch (...) {
        message_preserved = false;
    }
    CHECK(message_preserved,
          "rethrow preserves the original exception type and message",
          "message");
}

// -----------------------------------------------------------------------------------
// (8) constructor guard: a zero-capacity pool is invalid and fails fast.
// -----------------------------------------------------------------------------------
void run_constructor_guard() {
    bool threw = false;
    try {
        maintain::ThreadPool pool(0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw, "a zero-capacity pool fails fast at construction", "ctor");
}

// -----------------------------------------------------------------------------------
// (9) cross-batch epoch hammer: 500 back-to-back batches of ALTERNATING sizes
// (1, 8, 3) with max_workers 6 — the 8-job batches leave jobs queued for the
// claim loop, the 1-job batches strand 5 workers at the epoch boundary. A
// deterministic LCG picks an occasional single throwing slot in the
// guaranteed-to-start range (slot < min(job_count, max_workers)), so every
// throw is observed and the rethrow is deterministic: the lowest (only) index,
// exact type and message. NO sleeps; jobs are trivial. This pins the epoch
// re-sync at batch boundaries — a stale-epoch worker consuming the next
// batch's cursor would miss or double-fire jobs. The per-batch run-once checks
// are the catcher (an over-pushed finished counter alone would hang the drain
// wait, not fail a check): clean batches run every slot exactly once; throwing
// batches never run a slot more than once — the throw slot throws before
// recording, and any slot claimed after the stop flag is legitimately skipped.
// -----------------------------------------------------------------------------------
void run_cross_batch_epoch_hammer() {
    constexpr std::size_t kBatches = 500;
    constexpr std::size_t kSizes[3] = {1, 8, 3};
    constexpr std::size_t kMaxWorkers = 6;
    maintain::ThreadPool pool(kMaxWorkers);

    // Deterministic LCG (splitmix64-style constants): the hammer is fully
    // reproducible run-to-run.
    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto roll = [&rng]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return rng >> 33;  // top bits mix best
    };

    for (std::size_t b = 0; b < kBatches; ++b) {
        const std::size_t job_count = kSizes[b % 3];
        std::vector<std::size_t> runs(job_count, 0);
        // ~1/3 of batches throw, in a random slot that is guaranteed to start.
        const bool expect_throw = (roll() % 3) == 0;
        const std::size_t throw_slot =
            expect_throw ? roll() % std::min(job_count, kMaxWorkers) : 0;

        bool caught_any = false;
        bool rethrown_correctly = false;
        try {
            pool.run_batch(job_count,
                           [&, expect_throw, throw_slot](std::size_t index) {
                               if (expect_throw && index == throw_slot) {
                                   throw std::runtime_error("hammer-" +
                                                            std::to_string(index));
                               }
                               ++runs[index];
                           });
        } catch (const std::runtime_error& error) {
            caught_any = true;
            rethrown_correctly = std::string(error.what()) ==
                                 "hammer-" + std::to_string(throw_slot);
        } catch (...) {
            caught_any = true;  // wrong type: not the runtime_error we threw
            rethrown_correctly = false;
        }

        CHECK(caught_any == expect_throw,
              "a throwing batch rethrows and a clean batch returns", "hammer");
        if (expect_throw) {
            CHECK(rethrown_correctly,
                  "the batch rethrows the throwing slot with type and message "
                  "intact",
                  "hammer");
            // A throwing batch can never run a slot twice — that would be the
            // stale-epoch double-fire this hammer pins — and its throw slot
            // never records (it throws before ++runs). Any other slot may
            // legitimately run 0 times: slots claimed after the stop flag was
            // set are skipped by design.
            bool no_double_fire = runs[throw_slot] == 0;
            for (const std::size_t n : runs) {
                if (n > 1) {
                    no_double_fire = false;
                }
            }
            CHECK(no_double_fire,
                  "a throwing batch never runs a slot twice and its throw slot "
                  "never records",
                  "hammer");
        } else {
            bool all_once = true;
            for (const std::size_t n : runs) {
                if (n != 1) {
                    all_once = false;
                }
            }
            CHECK(all_once,
                  "a clean batch runs every job exactly once (no stale-epoch "
                  "double-fire or miss)",
                  "hammer");
        }
        CHECK(pool.worker_count() <= kMaxWorkers,
              "the pool must never grow past max_workers across batch boundaries",
              "hammer");
    }
}

}  // namespace

int main() {
    run_exactly_once_and_concurrent();
    run_worker_reuse();
    run_lowest_index_rethrow();
    run_drain_semantics();
    run_stop_flag_skip();
    run_destructor_joins();
    run_exception_message_preserved();
    run_constructor_guard();
    run_cross_batch_epoch_hammer();

    if (g_failures == 0) {
        std::printf("tree-rag-maintain-thread-pool-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-maintain-thread-pool-test: %d CHECK(S) FAILED\n",
                 g_failures);
    return EXIT_FAILURE;
}
