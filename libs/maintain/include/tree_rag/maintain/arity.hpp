#pragma once

#include <cstddef>

namespace tree_rag::maintain {

// The default hard branching-factor cap (ADR-0004 §2b): every internal node of a
// maintenance tree holds at most `kDefaultArityCap` children. ONE constant shared
// by the deterministic build recipe (BuildOptions), leaf insertion (InsertOptions)
// and the RC4 maintenance repairs (MaintainOptions), so every tree mutation
// enforces the same bound.
inline constexpr std::size_t kDefaultArityCap = 7;

}  // namespace tree_rag::maintain
