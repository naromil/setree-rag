# setr_maintain — the OFFLINE maintenance surface (ADR-0007 §3 §4). The TargetLLM
# abstract interface + concrete local OpenAI-compatible REST client (slice 4a), the
# deterministic insert_leaf maintenance API (slice 4b) — the no-LLM, pure-arithmetic
# synchronous insertion path (ADR-0004 §3a, ADR-0007 §9) — the offset-aware
# summarize_subtree maintenance API (slice 4c, ADR-0005 §3 (Fb″)): Target-LLM-driven
# parent-summary rewrites with ε-gated fidelity-anchor search and (E4) size
# enforcement under the Parent-Summary Size Constraint (PART 1) — and the RC4
# maintainer state machine (slice 4d, ADR-0005 §4 / ADR-0006 §3): the metric-gated
# maintenance of one subtree (depth-anomaly flatten, arity-breach deferral,
# RC3/flagged-child regroup with LLM clustering for sets < k_min and Leiden
# deferred, RC2 re-summary floor with restructure escalation) plus the
# maintenance gate and the post-order maintenance_sweep walk — and the
# host-facing pass layer (slice 4e, ADR-0004 §3b / ADR-0006 §3): the
# clean-state calibration-baseline refresh (lower-middle medians over
# internal nodes, at the end of full clean builds and after a component
# rebuild), and the event-driven
# run_maintenance_pass (ADR-0021 — no routine 5-minute cadence) with per-node
# runtime-error isolation and a single
# end-of-pass save_tree (plus the trigger_maintain convenience). The maintainers
# depend only on core's abstract Embedder/TreeStore/TargetLLM interfaces (the
# concrete store is injected by the caller), so just as setr_store binds
# libsqlite3, this library binds libcurl (transport) and nlohmann/json (wire format)
# — the online/offline seam stays intact because setr_core never links these.
#
# Dependencies found via pkg-config (verified on this system: `libcurl`, `nlohmann_json`
# both present). No hard-coded include paths.
find_package(PkgConfig REQUIRED)
pkg_check_modules(CURL REQUIRED IMPORTED_TARGET libcurl>=7.84)
pkg_check_modules(NLOHMANN_JSON REQUIRED IMPORTED_TARGET nlohmann_json)

# The Phase 2 ThreadPool (per-community batch jobs) uses std::thread/std::mutex
# -> Threads. Tests that exercise it (tests/maintain/thread_pool_test.cpp) also
# link Threads explicitly.
find_package(Threads REQUIRED)

add_library(setr_maintain STATIC
    src/insert_leaf.cpp
    src/maintenance_pass.cpp
    src/leiden.cpp
    src/clustering.cpp
    src/cluster_hierarchy.cpp
    src/component_rebuild.cpp
    src/build_tree.cpp
    src/openai_compatible_llm.cpp
    src/summarize_draft.cpp
    src/summarize_subtree.cpp
    src/thread_pool.cpp
)

target_include_directories(setr_maintain PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Links core (ADR-0007 §3 requires maintain -> core). The concrete store/embedder stay
# OUT of maintain's link line on purpose: insert_leaf works against core's abstract
# Embedder/TreeStore interfaces, and the caller injects the concrete SqliteTreeStore
# (setr_store) — so maintain remains free of libsqlite3/ONNX while the offline
# seam stays linker-enforced.
target_link_libraries(setr_maintain PUBLIC
    setr_core
    PkgConfig::CURL
    PkgConfig::NLOHMANN_JSON
    Threads::Threads
)

setr_configure_target(setr_maintain)
