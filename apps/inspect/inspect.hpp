#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "setr/core/tree.hpp"

namespace setr::inspect {

struct Options {
    std::string db_path;
    std::optional<std::uint64_t> node_id;
    bool flat = false;
    bool json = false;
    bool full_vectors = false;
    std::optional<std::size_t> top_loss;
    std::optional<std::size_t> top_fidelity;
    std::optional<std::size_t> top_faithfulness;
    std::size_t truncate = 60;
    bool help = false;
    bool host = false;
    std::uint16_t port = 8123;
    bool open_browser = true;
};

struct NodeInfo {
    std::uint64_t id = 0;
    std::string text;
    bool is_leaf = false;
    float loss = 0.0F;
    float fidelity_norm = 0.0F;
    std::optional<int> faithfulness;
    std::uint32_t subtree_depth = 0;
    std::size_t arity = 0;
    std::size_t depth = 0;
    std::optional<std::uint64_t> parent;
    std::vector<std::uint64_t> child_ids;
    std::vector<float> fidelity;
    std::size_t embedding_dim = 0;
    std::vector<float> embedding;
    std::vector<float> embedding_head;
};

struct Inspection {
    std::vector<NodeInfo> nodes;
    std::uint64_t root_id = 0;
    std::size_t node_count = 0;
    std::size_t leaf_count = 0;
    std::size_t internal_count = 0;
    std::size_t max_depth = 0;
    std::size_t max_arity = 0;
    float loss_baseline = 0.0F;
    float fidelity_baseline = 0.0F;
    bool defaults_in_effect = false;
    std::vector<std::string> warnings;
};

Options parse_args(int argc, char **argv);
enum class ProbeStatus : std::uint8_t { Ok, NotSqlite, MissingTable };
struct ProbeResult {
    ProbeStatus status = ProbeStatus::Ok;
    std::string missing_table;
    bool root_row_present = false;
};
ProbeResult probe_readonly_db(const std::string &path);
Inspection load_inspection(const core::Tree &tree, float loss_baseline, float fidelity_baseline,
                           std::optional<std::uint64_t> wanted, bool root_row_present);
std::string format_dump(const Inspection &in, std::size_t truncate);
std::string format_node_text(const Inspection &in, std::uint64_t id);
std::string format_flat(const Inspection &in, std::size_t truncate);
std::string format_json(const Inspection &in, bool full_vectors,
                        std::optional<std::uint64_t> node_only);
// TopBy selects the ranking for top_indices/format_top. CLI/host top faithfulness is always
// lowest-first (most unfaithful top, unknown last); the web Flat table allows asc/desc toggle
// (null last either way) — intentional asymmetry.
enum class TopBy : std::uint8_t { Loss, Fidelity, Faithfulness };
std::string format_top(const Inspection &in, bool by_loss, std::size_t n, std::size_t truncate);
std::string format_top(const Inspection &in, TopBy by, std::size_t n, std::size_t truncate);
std::vector<std::size_t> top_indices(const Inspection &inspection, bool by_loss, std::size_t n);
std::vector<std::size_t> top_indices(const Inspection &inspection, TopBy by, std::size_t n);
std::string format_warnings(const Inspection &in);

}  // namespace setr::inspect
