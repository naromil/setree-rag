#pragma once

#include <optional>
#include <vector>

#include "setr/core/embedding.hpp"

namespace setr::core {

// Faithfulness for the assemble_context tag — pure cosine of centroid drift.
//
// Definition (ADR-0003): fid(P) = centroid(leaves(P)) − emb(P), so
// centroid(P) = emb(P) + fid(P).  For a leaf fid is empty/zero and
// centroid is its own embedding, giving faithfulness 100.
//
//   r   = ‖centroid‖
//   cos = dot(emb, centroid) / (‖emb‖ · r)  // clamped to [−1,1], r<eps → unknown
//   faithfulness = round(100 · cos)          // ∈ [−100, 100]
//
// Pure cosine — cheap, elegant, only direction matters (‖centroid‖ is a
// denominator for direction; magnitude is not penalised).  Rapidly decreasing
// when stale (cos 0.32 → 32% vs old forgiving 96%); most normal nodes stay
// relatively high but recalibrated (median healthy ≈84%).  The diverse-root
// case where children cancel and centroid is near-zero is handled by r < eps
// → faithfulness: unknown (cannot be defined without direction).  Leaves
// (empty fidelity or ‖fid‖ < eps) return 100 without computing the cosine.
constexpr double kFaithfulnessEpsilon = 1e-6;

// Pure function (Law 3: Atomic Predictability): same inputs → same −100..100
// integer or nullopt (unknown), no hidden mutation.  Early exits at the top
// (Law 1) and fails fast on dimension mismatch (Law 4).
std::optional<int> compute_faithfulness(const Embedding &emb, const std::vector<float> &fidelity);

// Convenience overload when fidelity is already wrapped as an Embedding
// (empty fidelity still means leaf → 100).
std::optional<int> compute_faithfulness(const Embedding &emb, const Embedding &fidelity);

}  // namespace setr::core
