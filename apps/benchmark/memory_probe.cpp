#include "memory_probe.hpp"

#include <sys/utsname.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace tree_rag::bench {

namespace {

constexpr std::chrono::milliseconds kSampleCadence{100};

}  // namespace

std::size_t read_vmrss_kib() {
    std::ifstream status("/proc/self/status");
    if (!status) {
        throw std::runtime_error("cannot open /proc/self/status");
    }
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) != 0) {
            continue;
        }
        const std::size_t digits = line.find_first_of("0123456789");
        if (digits == std::string::npos) {
            throw std::runtime_error("VmRSS line carries no value: \"" + line + "\"");
        }
        char* end = nullptr;
        const unsigned long long value = std::strtoull(line.c_str() + digits, &end, 10);
        if (end == line.c_str() + digits) {
            throw std::runtime_error("VmRSS value is not a number: \"" + line + "\"");
        }
        if (value > std::numeric_limits<std::size_t>::max()) {
            throw std::runtime_error("VmRSS value overflows size_t: \"" + line + "\"");
        }
        return static_cast<std::size_t>(value);
    }
    throw std::runtime_error("/proc/self/status has no VmRSS line");
}

std::optional<std::size_t> try_read_vmrss_kib(const char* metric) {
    try {
        return read_vmrss_kib();
    } catch (const std::runtime_error& ex) {
        std::fprintf(stderr, "tree-rag-benchmark: warning: %s excluded — %s\n", metric,
                     ex.what());
        return std::nullopt;
    }
}

PeakRssSampler::PeakRssSampler() {
    thread_ = std::thread(&PeakRssSampler::sample_loop, this);
}

PeakRssSampler::~PeakRssSampler() {
    stop();
}

void PeakRssSampler::stop() {
    bool expected = true;
    if (running_.compare_exchange_strong(expected, false) && thread_.joinable()) {
        thread_.join();
    }
}

void PeakRssSampler::sample_loop() {
    while (running_.load(std::memory_order_relaxed)) {
        try {
            const std::size_t rss = read_vmrss_kib();
            std::size_t current = peak_.load(std::memory_order_relaxed);
            while (rss > current &&
                   !peak_.compare_exchange_weak(current, rss, std::memory_order_relaxed)) {
            }
        } catch (const std::runtime_error& ex) {
            // One-line warning naming the excluded metric; /proc does not heal
            // mid-run, so sampling ends (the peak stays 0 and is reported as such).
            std::fprintf(stderr, "tree-rag-benchmark: warning: peak_rss_mb excluded — %s\n",
                         ex.what());
            return;
        }
        std::this_thread::sleep_for(kSampleCadence);
    }
}

MachineInfo read_machine_info() {
    MachineInfo info;
    struct utsname name {};
    if (::uname(&name) == 0) {
        info.arch = name.machine;
    } else {
        info.arch = "unknown";
    }
    info.hw_threads = std::thread::hardware_concurrency();

    std::ifstream meminfo("/proc/meminfo");
    if (meminfo) {
        std::string line;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) != 0) {
                continue;
            }
            const std::size_t digits = line.find_first_of("0123456789");
            if (digits != std::string::npos) {
                char* end = nullptr;
                const unsigned long long kib =
                    std::strtoull(line.c_str() + digits, &end, 10);
                if (end != line.c_str() + digits) {
                    std::ostringstream out;
                    out << std::fixed << std::setprecision(1)
                        << (static_cast<double>(kib) / (1024.0 * 1024.0)) << " GiB";
                    info.mem_total = out.str();
                }
            }
            break;
        }
    }
    if (info.mem_total.empty()) {
        info.mem_total = "unknown";
    }
    return info;
}

}  // namespace tree_rag::bench
