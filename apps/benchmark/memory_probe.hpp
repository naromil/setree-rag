#pragma once

#include <atomic>
#include <cstddef>
#include <optional>
#include <string>
#include <thread>

namespace tree_rag::bench {

// Parses the "VmRSS:" line of /proc/self/status (resident set size, KiB).
// Throws std::runtime_error on ANY failure (missing file, missing line,
// unparsable value) — callers convert that into the documented one-line stderr
// warning that NAMES the excluded metric; a silent 0 is never acceptable.
std::size_t read_vmrss_kib();

// Reads VmRSS and converts a failure into the app's one-line stderr warning
// naming `metric` ("rss_delta_mb" / "peak_rss_mb"). nullopt = metric excluded.
std::optional<std::size_t> try_read_vmrss_kib(const char* metric);

// Background VmRSS sampler: reads read_vmrss_kib() at ~100 ms cadence from a
// std::thread, keeping the running peak in an atomic. Active during the embed +
// build phases; stop() joins the thread (idempotent; the destructor stops too).
// A read failure warns ONCE (naming the excluded metric) and ends sampling —
// /proc/self/status does not heal mid-run.
class PeakRssSampler {
   public:
    PeakRssSampler();
    ~PeakRssSampler();

    PeakRssSampler(const PeakRssSampler&) = delete;
    PeakRssSampler& operator=(const PeakRssSampler&) = delete;

    // Idempotent: signals stop and joins the sampling thread.
    void stop();

    std::size_t peak_kib() const { return peak_.load(std::memory_order_relaxed); }

    // Zeroes the running peak. The benchmark resets before each rung's embed +
    // build phases so peak_kib() reports that rung's WINDOW peak, not a
    // cumulative max across rungs.
    void reset_peak() { peak_.store(0, std::memory_order_relaxed); }

   private:
    void sample_loop();

    std::atomic<bool> running_{true};
    std::atomic<std::size_t> peak_{0};
    std::thread thread_;
};

// One-shot machine description for the run header: `uname -m`, hardware
// concurrency, and /proc/meminfo MemTotal — each GUARDED (failure degrades to
// "unknown", never a crash).
struct MachineInfo {
    std::string arch;        // e.g. "x86_64" / "aarch64" / "unknown"
    unsigned hw_threads{0};  // std::thread::hardware_concurrency(); 0 = unknown
    std::string mem_total;   // e.g. "31.3 GiB" / "unknown"
};

MachineInfo read_machine_info();

}  // namespace tree_rag::bench
