#pragma once
// The engine's passive maintenance state: the mutation queue, the pending
// maintenance request, the in-memory HIT oracle and the pass counters. Plain
// data + two mutexes — no thread, no wakeup machinery. The queue has its own
// mutex (enqueue ops take only it, so an ack never waits for a pass); the pass
// holds the caller's writer-only mutation_mutex for its whole duration and pops
// under the queue mutex.

#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "setr/core/hierarchy_state.hpp"

namespace setr::app {

struct InsertMutation {
    std::string assertion;
};
struct BuildMutation {
    std::vector<std::string> assertions;
};
struct ResetMutation {
    // Optional archive destination, applied by the run at apply time: the
    // archive copy reads the live db file, which only the run may touch while it
    // owns the connection (the reset op enqueues after only filesystem-safe
    // checks; nullopt = no archive).
    std::optional<std::string> archive_path;
};
using Mutation = std::variant<InsertMutation, BuildMutation, ResetMutation>;

struct MaintenanceState {
    std::mutex queue_mutex;                // guards `queue`
    std::deque<Mutation> queue;            // FIFO; fully popped per maintenance_run
    bool maintain_requested{false};        // set by trigger_maintain, cleared by maintenance_run
    setr::core::HierarchyState hierarchy;  // the oracle, in memory across runs
    // Cumulative pass counters for the "maintenance pass complete: …" text.
    std::size_t levels_rebuilt{0}, parents_created{0}, wrappers_created{0}, empty_nodes{0},
        reused_nodes{0}, nodes_re_summarized{0}, errors{0};

    bool queue_empty() {
        std::lock_guard<std::mutex> lock(queue_mutex);
        return queue.empty();
    }
};

}  // namespace setr::app
