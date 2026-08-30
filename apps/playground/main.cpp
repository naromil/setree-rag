#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "setr/core/capability.hpp"
#include "setr/core/context.hpp"
#include "setr/core/embedder.hpp"
#include "setr/core/embedding.hpp"
#include "setr/core/fidelity.hpp"
#include "setr/core/query.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_cover.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/embed/onnx_embedder.hpp"

namespace core = setr::core;
namespace embed = setr::embed;

// =============================================================================
// Helper: simple timer for benchmarking the query path
// =============================================================================
class Timer {
    std::chrono::high_resolution_clock::time_point start_;

  public:
    Timer() : start_(std::chrono::high_resolution_clock::now()) {}

    auto elapsed() const {
        const auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double>(now - start_).count();
    }

    void reset() { start_ = std::chrono::high_resolution_clock::now(); }
};

std::ostream &operator<<(std::ostream &os, const Timer &t) {
    return os << std::fixed << std::setprecision(6) << t.elapsed() << "s";
}

// =============================================================================
// Fake embedder: a deterministic test double so lib/core needs no ONNX dependency.
// Returns explicit override vectors when present, else deterministic pseudo-random
// vectors (seeded by text hash) of the ambient dimension.
// =============================================================================
class FakeEmbedder : public core::Embedder {
  public:
    explicit FakeEmbedder(std::size_t dim) : dim_(dim) {}

    std::vector<float> embed(std::string_view text) const override {
        const auto it = overrides_.find(std::string(text));
        if (it != overrides_.end()) {
            return it->second;
        }

        std::vector<float> vec(dim_);
        std::mt19937 gen(static_cast<std::uint32_t>(std::hash<std::string>{}(std::string(text))));
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        for (float &value : vec) {
            value = dist(gen);
        }
        return vec;
    }

    std::size_t dim() const override { return dim_; }

    void set(std::string text, std::vector<float> vec) {
        overrides_[std::move(text)] = std::move(vec);
    }

  private:
    std::size_t dim_;
    std::unordered_map<std::string, std::vector<float>> overrides_;
};

float fidelity_magnitude(const core::Node &node) {
    return std::sqrt(std::accumulate(node.fidelity.begin(), node.fidelity.end(), 0.0F,
                                     [](float acc, float value) { return acc + value * value; }));
}

void print_fidelity(const core::Tree &tree, core::NodeId id, std::size_t depth) {
    const core::Node &node = tree.node(id);
    std::cout << std::string(depth * 2, ' ') << "[id=" << id << "] "
              << (node.is_leaf ? "LEAF    " : "INTERNAL") << " ||fidelity||=" << std::fixed
              << std::setprecision(3) << fidelity_magnitude(node) << " loss=" << node.loss << "  \""
              << node.text << "\"\n";
    for (core::NodeId child : tree.children(id)) {
        print_fidelity(tree, child, depth + 1);
    }
}

// Build a node with only the identity fields set; the rest use Node's defaults.
core::Node make_node(std::string text, bool is_leaf) {
    core::Node node;
    node.text = std::move(text);
    node.is_leaf = is_leaf;
    return node;
}

int main() {
    constexpr std::size_t kDim = 4;

    FakeEmbedder embedder(kDim);

    // ========================================================================
    // Build a small hand-fabricated in-memory tree (arena, index-addressed):
    //     root (internal)
    //     ├─ A (internal)  a1, a2            (leaves)
    //     └─ B (internal)  b1, b2, b3        (leaves)
    // ========================================================================
    core::Tree tree;
    tree.add_node(make_node("user's overall technical profile", false));  // id 0 (root)
    tree.add_node(make_node("development setup and tooling", false));     // id 1 (A)
    tree.add_node(make_node("daily workflows and habits", false));        // id 2 (B)
    tree.add_node(make_node("uses SSH keys for authentication", true));   // id 3 (a1)
    tree.add_node(make_node("prefers tmux for long sessions", true));     // id 4 (a2)
    tree.add_node(make_node("checks email every morning", true));         // id 5 (b1)
    tree.add_node(make_node("uses vim for edits", true));                 // id 6 (b2)
    tree.add_node(make_node("runs tests before each commit", true));      // id 7 (b3)

    constexpr core::NodeId kRoot = 0;
    constexpr core::NodeId kA = 1;
    constexpr core::NodeId kB = 2;
    tree.node(kA).child_ids = {3, 4};
    tree.node(kB).child_ids = {5, 6, 7};
    tree.node(kRoot).child_ids = {kA, kB};

    // Embed the prompt up front: the B node's override below steers B's *fidelity*
    // into exact alignment with this normalized prompt so B is deterministically
    // not-capable regardless of the pseudo-random leaf embeddings.
    const auto pick_prompt = [&](std::string_view text) { return embedder.embed_normalized(text); };
    const core::Embedding q_unit = pick_prompt("how does the user manage their developer tooling?");

    // Fix the two branches to demonstrate BOTH traversal behaviours deterministically:
    //   * A's embedding is the NORMALIZED child mean m̂ → zero fidelity; loss(A) =
    //     dispersion 1−‖m(A)‖ ≈ 0.359 (zero fidelity no longer implies zero loss; m(A)
    //     is the raw mean, ‖m(A)‖ ≈ 0.641), so A is deterministically "capable" (select
    //     A, halt descent).
    //   * B's summary embedding is forced far from its leaf centroid so fidelity(B)
    //     points in the prompt's own direction; capability(B) >= τ, so B is
    //     deterministically "not capable": B is selected and its leaves are popped on
    //     prompt-aligned scores (b1 scores below τ and stays covered by B).
    {
        const std::vector<float> a1 = embedder.embed(tree.node(3).text);
        const std::vector<float> a2 = embedder.embed(tree.node(4).text);
        std::vector<float> a_mean(kDim);
        for (std::size_t d = 0; d < kDim; ++d) {
            a_mean[d] = (a1[d] + a2[d]) * 0.5F;
        }
        // L2-normalize the raw child mean in place: emb(A) = m̂(A), so fidelity(A) = 0
        // exactly under the new recurrence (only the NORMALIZED mean zeroes fidelity).
        float a_norm = 0.0F;
        for (std::size_t d = 0; d < kDim; ++d) {
            a_norm += a_mean[d] * a_mean[d];
        }
        a_norm = std::sqrt(a_norm);
        for (std::size_t d = 0; d < kDim; ++d) {
            a_mean[d] /= a_norm;
        }
        embedder.set(tree.node(kA).text, std::move(a_mean));

        const std::vector<float> b1 = embedder.embed(tree.node(5).text);
        const std::vector<float> b2 = embedder.embed(tree.node(6).text);
        const std::vector<float> b3 = embedder.embed(tree.node(7).text);
        std::vector<float> b_mean(kDim);
        for (std::size_t d = 0; d < kDim; ++d) {
            b_mean[d] = (b1[d] + b2[d] + b3[d]) / 3.0F;
        }
        // L2-normalize the raw child mean in place BEFORE subtracting q_unit:
        // emb(B) = m̂(B) − q_unit ⇒ fidelity(B) = m̂(B) − emb(B) = q_unit exactly.
        float b_norm = 0.0F;
        for (std::size_t d = 0; d < kDim; ++d) {
            b_norm += b_mean[d] * b_mean[d];
        }
        b_norm = std::sqrt(b_norm);
        for (std::size_t d = 0; d < kDim; ++d) {
            b_mean[d] /= b_norm;
        }
        // emb(B) = m̂(B) − q_unit ⇒ fidelity(B) = q_unit exactly (‖fid‖ = 1);
        // loss(B) = 1 + (1−‖m(B)‖) ≈ 1.181 (‖m(B)‖ ≈ 0.819); per-level ≈ 0.591;
        // capability(B) ≈ 1.96 in the demo run, well above τ = 0.5.
        for (std::size_t d = 0; d < kDim; ++d) {
            b_mean[d] -= q_unit.values[d];
        }
        embedder.set(tree.node(kB).text, std::move(b_mean));
    }

    // Set each node's OWN embedding emb(this) from the fake embedder (design (B)):
    // the DP reads every child's own_embedding out of the arena, so leaves and
    // internals alike carry their own vector. The A/B overrides above are honored
    // because embed() consults the override map by node text.
    const std::array<core::NodeId, 8> all_ids{kRoot, kA, kB, 3u, 4u, 5u, 6u, 7u};
    for (const core::NodeId id : all_ids) {
        core::Node &node = tree.node(id);
        node.own_embedding = core::Embedding{embedder.embed(node.text)};
    }

    // ========================================================================
    // Run the additive fidelity/loss DP (ADR-0003 §3-§4). Pure arithmetic over
    // the stored own_embeddings — no embedder hook is threaded anymore.
    // ========================================================================
    std::cout << "=== Additive fidelity/loss DP (dim=" << kDim << ") ===\n";
    core::compute_fidelity_loss(tree, kDim);
    core::compute_subtree_depths(tree);
    print_fidelity(tree, kRoot, 0);

    // ========================================================================
    // Query path: pick a cut, assemble context, time it.
    // ========================================================================
    core::Calibration calib{/*beta=*/1.0F, /*tau=*/0.5F};
    constexpr std::size_t kMaxTokens = 4096;

    std::cout << "\n=== Query path: select_tree_cover + assemble_context (direct) ===\n";
    Timer timer;
    const core::TreeCover cut = core::select_tree_cover(tree, embedder, q_unit, calib, kMaxTokens);
    const std::string context = core::assemble_context(cut, kMaxTokens);
    const double elapsed = timer.elapsed();

    std::cout << "calibration: beta=" << calib.beta;
    if (calib.tau.has_value()) {
        std::cout << " tau=" << *calib.tau;
    }
    std::cout << '\n';
    std::cout << "max_tokens=" << kMaxTokens << " selected=" << cut.nodes.size()
              << " token_count=" << cut.token_count << '\n';
    std::cout << "query path (embed+traverse+assemble): " << timer << '\n';

    // Per-child capability needs each node's parent; build a parent map once.
    std::unordered_map<core::NodeId, core::NodeId> parent_of;
    std::function<void(core::NodeId)> build_parents = [&](core::NodeId id) {
        for (core::NodeId child : tree.children(id)) {
            parent_of[child] = id;
            build_parents(child);
        }
    };
    build_parents(kRoot);

    std::cout << "\n--- Selected nodes (tree cover: every leaf covered at least once) ---\n";
    for (const core::SelectedNode &selected : cut.nodes) {
        const core::Node &node = *selected.node;
        const auto parent_it = parent_of.find(selected.id);
        const float score =
            parent_it == parent_of.end()
                ? 0.0F  // the root has no parent — no per-child score
                : core::capability_score(tree.node(parent_it->second), node, q_unit, calib);
        // Annotate which traversal behaviour led to each selection.
        std::string_view behaviour = "leaf (always selected)";
        if (selected.id == kA) {
            behaviour = "A: internal, selected";
        } else if (selected.id == kB) {
            behaviour = "B: internal, selected";
        }
        std::cout << "  depth=" << selected.depth << " id=" << selected.id
                  << (node.is_leaf ? " LEAF " : " INTR ") << " capability=" << std::fixed
                  << std::setprecision(3) << score << "  [" << behaviour << "]  \"" << node.text
                  << "\"\n";
    }

    std::cout << "\n--- Assembled context (" << context.size() << " chars) ---\n" << context;

    // ========================================================================
    // Public query surface (ADR-0007 Decision 7): the host-embedding seam. retrieve()
    // re-embeds the prompt once and must yield the exact same cut + context as the
    // hand-threaded direct path above (same embedder, tree, calibration, budget).
    // ========================================================================
    std::cout << "\n=== Public query surface: retrieve + assemble_context ===\n";
    {
        Timer qtimer;
        const core::TreeCover qcut = core::retrieve(
            tree, embedder, calib, "how does the user manage their developer tooling?", kMaxTokens);
        const std::string qcontext = core::assemble_context(qcut, kMaxTokens);
        const bool same_cut = (qcut.nodes.size() == cut.nodes.size()) && [&] {
            // NOLINTNEXTLINE(bugprone-inc-dec-in-conditions) -- canonical for-loop (false positive)
            for (std::size_t i = 0; i < cut.nodes.size(); ++i) {
                if (qcut.nodes[i].id != cut.nodes[i].id ||
                    qcut.nodes[i].depth != cut.nodes[i].depth) {
                    return false;
                }
            }
            return true;
        }();
        std::cout << "retrieve: selected=" << qcut.nodes.size()
                  << " token_count=" << qcut.token_count
                  << " same_cut_as_direct_path=" << (same_cut ? "yes" : "NO")
                  << " context_identical=" << (qcontext == context ? "yes" : "NO") << " (elapsed "
                  << qtimer << ")\n";
    }

    std::cout << "\n=== Real embedder demo (all-MiniLM-L6-v2 via ONNX) ===\n";
    {
        // Gated gracefully: only runs when the model file is present on disk.
        std::error_code ec;
        const std::filesystem::path model = embed::default_all_minilm_model_path();
        if (!std::filesystem::exists(model, ec)) {
            std::cout << "model not present at " << model
                      << " — run scripts/fetch_all_minilm_l6_v2.sh; skipping.\n";
        } else {
            try {
                embed::OnnxEmbedder em(model, embed::default_all_minilm_vocab_path());
                const auto v = em.embed("the quick brown fox jumps over the lazy dog");
                double n = 0.0;
                for (const float x : v)
                    n += static_cast<double>(x) * static_cast<double>(x);
                std::cout << "dim=" << em.dim() << " L2_norm=" << std::fixed << std::setprecision(4)
                          << std::sqrt(n) << " first5=" << v[0] << " " << v[1] << " " << v[2] << " "
                          << v[3] << " " << v[4] << '\n';
            } catch (const std::exception &ex) {
                std::cout << "embedder demo failed: " << ex.what() << '\n';
            }
        }
    }

    std::cout << "\nSmoke test complete (elapsed " << elapsed << "s).\n";
    return 0;
}
