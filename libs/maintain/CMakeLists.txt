# setr_maintain — the OFFLINE maintenance surface (ADR-0007 §3 §4). The TargetLLM
# abstract interface + concrete local OpenAI-compatible REST client (slice 4a), the
# deterministic insert_leaf maintenance API (slice 4b) — the no-LLM, pure-arithmetic
# synchronous insertion path with the leaf-root wrap (ADR-0004 §3a, ADR-0007 §9,
# ADR-0024 §1) — the offset-aware summarize_subtree maintenance API (slice 4c,
# ADR-0005 §3 (Fb″)): Target-LLM-driven parent-summary rewrites with ε-gated
# fidelity-anchor search and (E4) size enforcement under the Parent-Summary Size
# Constraint (PART 1) — the LLM-free hierarchy primitives (build_tree, the shared
# cluster_hierarchy loop, leiden) — and the host-facing pass layer: the event-driven
# run_maintenance_pass (ADR-0021 — no routine 5-minute cadence) and its incremental
# HIT-oracle rebuild (ADR-0023), which clean-skips on an unchanged level 0, runs the
# per-level dirty loop against the persisted HierarchyState oracle (affected-
# community natural_subcluster with parent preservation, G1 kNN patching), then
# re-summarizes the faithfulness-gated nodes with per-node runtime-error isolation
# and one end-of-pass save_tree_with_hierarchy (plus the trigger_maintain
# convenience). No calibration baselines, no component rebuild, no loss gate. The
# maintainers depend only on core's abstract Embedder/TreeStore/TargetLLM
# interfaces (the concrete store is injected by the caller), so just as setr_store
# binds libsqlite3, this library binds libcurl (transport) and nlohmann/json
# (wire format) — the online/offline seam stays intact because setr_core never
# links these.
#
# Dependencies found via pkg-config (verified on this system: `libcurl`, `nlohmann_json`
# both present). No hard-coded include paths; the imports themselves live in
# cmake/setr_deps.cmake (shared with the engine and the engine tests).
include(${CMAKE_SOURCE_DIR}/cmake/setr_deps.cmake)

# The Phase 2 ThreadPool (per-community batch jobs) uses std::thread/std::mutex
# -> Threads (Threads::Threads, resolved by the module above). Tests that
# exercise it (tests/maintain/thread_pool_test.cpp) also link Threads explicitly.

add_library(setr_maintain STATIC
    src/insert_leaf.cpp
    src/maintenance_pass.cpp
    src/leiden.cpp
    src/clustering.cpp
    src/cluster_hierarchy.cpp
    src/incremental_rebuild.cpp
    src/build_tree.cpp
    src/openai_compatible_llm.cpp
    src/summarize_draft.cpp
    src/summarize_subtree.cpp
    src/thread_pool.cpp
)

target_include_directories(setr_maintain PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# ADR-0023 Decision 3: maintain now depends on setr_store for HierarchyState atomic save via SqliteTreeStore (header-only, no circular link: store header -> maintain via filesystem path, maintain -> store via target). This breaks ADR-0007 §3 seam intentionally for atomic hierarchy persist.
target_link_libraries(setr_maintain PUBLIC
    setr_core
    setr_store
    PkgConfig::CURL
    PkgConfig::NLOHMANN_JSON
    Threads::Threads
)

setr_configure_target(setr_maintain)
