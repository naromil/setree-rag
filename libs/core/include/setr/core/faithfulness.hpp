#pragma once

#include <optional>
#include <vector>

#include "setr/core/embedding.hpp"

namespace setr::core {

// Faithfulness for the assemble_context tag — forgiving cosine of centroid drift.
//
// Definition (ADR-0003): fid(P) = centroid(leaves(P)) − emb(P), so
// centroid(P) = emb(P) + fid(P).  For a leaf fid is empty/zero and
// centroid is its own embedding, giving faithfulness 100.
//
// The faithfulness is the cosine between the summary embedding and its leaf
// centroid, mapped from [−1,1] → [0,1] → [0,100] with a power gamma:
//
//   r   = ‖centroid‖
//   cos = dot(emb, centroid) / (‖emb‖ · r)  // clamped to [−1,1], r<eps → unknown
//   faithfulness = 100 · pow((1 + cos) / 2, gamma)  // gamma 0.10 by default
//
// Gamma captures "not-wrong / generic-ok" — mainly angle, not scale.  r is
// only a denominator for direction; magnitude is not penalised.  The diverse-
// root case where children cancel and centroid is near-zero is handled by
// r < eps → faithfulness: unknown (faithfulness cannot be defined without
// direction).  Leaves (empty fidelity or ‖fid‖ < eps) return 100 without
// computing the cosine.
constexpr double kDefaultFaithfulnessGamma = 0.10;
constexpr double kFaithfulnessGammaMax = 5.0;
constexpr double kFaithfulnessEpsilon = 1e-6;

// Pure function (Law 3: Atomic Predictability): same inputs → same 0-100
// integer or nullopt (unknown), no hidden mutation.  Early exits at the top
// (Law 1) and fails fast on dimension mismatch (Law 4).  Gamma must be finite
// and in (0, 5].
std::optional<int> compute_faithfulness(const Embedding &emb, const std::vector<float> &fidelity,
                                        double gamma = kDefaultFaithfulnessGamma);

// Convenience overload when fidelity is already wrapped as an Embedding
// (empty fidelity still means leaf → 100).
std::optional<int> compute_faithfulness(const Embedding &emb, const Embedding &fidelity,
                                        double gamma = kDefaultFaithfulnessGamma);

}  // namespace setr::core
