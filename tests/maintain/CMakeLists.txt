# Maintain tests — ten suites over libs/maintain (the offline maintenance lib):
#
#  * setr_maintain_llm_test (openai_compatible_llm_test.cpp) — the TargetLLM
#    interface + the OpenAI-compatible REST client against an in-process TCP mock
#    server (loopback only, no subprocess, no external network), so it runs
#    un-gated inside ctest. Needs std::thread -> Threads::Threads.
#  * setr_maintain_insert_leaf_test (insert_leaf_test.cpp) — the deterministic
#    leaf-insertion API (placement rule, Layer Invariant, DP propagation,
#    fail-fast, descent mode). Links the REAL SqliteTreeStore (setr_store) for the
#    persistence round-trip; the rest are pure arithmetic + fake doubles.
#  * setr_maintain_summarize_subtree_test (summarize_subtree_test.cpp) — the
#    offset-aware summarizer: (Fb″) anchor search, the C1 prompt, the soft output
#    cap, (E4) bounded-size enforcement and input truncation. No store.
#  * setr_maintain_leiden_test (leiden_test.cpp) — the deterministic Leiden
#    community detector over hand-built Graph fixtures (partition properties,
#    connectivity, refinement, determinism). No store.
#  * setr_maintain_build_tree_test (build_tree_test.cpp) — the full initial build
#    (per-level clustering, deferred summarization, concurrency parity); the
#    build's inside persistence drives the REAL SqliteTreeStore.
#  * setr_maintain_thread_pool_test (thread_pool_test.cpp) — the lazy worker pool
#    (lazy spawn, reuse, drain semantics, lowest-index rethrow). Threads only.
#  * setr_maintain_fidelity_pass_test (fidelity_pass_test.cpp) — the whole-tree
#    faithfulness re-summarization leg (gate, leaf-parent handling, per-node error
#    isolation, deferred-DP canonicality, stale ancestor). No store.
#  * setr_maintain_cluster_hierarchy_test (cluster_hierarchy_test.cpp) — the shared
#    multi-level clustering primitive (shape parity with build_tree, root-clobber
#    guard, depths at creation, oracle alignment). No store.
#  * setr_maintain_maintenance_pass_test (maintenance_pass_test.cpp) — the
#    host-facing two-phase drain pass and trigger_maintain, with per-node error
#    isolation; persistence cases link the REAL SqliteTreeStore.
#  * setr_maintain_incremental_rebuild_test (incremental_rebuild_test.cpp) — the
#    ADR-0023 incremental HIT-oracle rebuild: G1 kNN patching, the HierarchyState
#    oracle round-trip, faithfulness-gated reuse, clean skip, parent preservation
#    and determinism. Links setr_store; also uses the maintain src dir for the
#    shared cluster_util detail header.
# Threads::Threads comes from the shared dependency module (cmake/setr_deps.cmake,
# included by libs/maintain); never re-declared per directory.
add_executable(setr_maintain_llm_test openai_compatible_llm_test.cpp)
target_link_libraries(setr_maintain_llm_test PRIVATE setr_maintain Threads::Threads)
set_target_properties(setr_maintain_llm_test PROPERTIES
    OUTPUT_NAME "setr-maintain-llm-test")
setr_configure_target(setr_maintain_llm_test)
target_include_directories(setr_maintain_llm_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_llm_test)

add_executable(setr_maintain_insert_leaf_test insert_leaf_test.cpp)
target_link_libraries(setr_maintain_insert_leaf_test PRIVATE
    setr_maintain setr_store)
set_target_properties(setr_maintain_insert_leaf_test PROPERTIES
    OUTPUT_NAME "setr-maintain-insert-leaf-test")
setr_configure_target(setr_maintain_insert_leaf_test)
target_include_directories(setr_maintain_insert_leaf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_insert_leaf_test)

# The offset-aware summarize_subtree test is pure arithmetic + fake doubles: it needs
# only setr_maintain (which PUBLIC-links setr_core) — no store.
add_executable(setr_maintain_summarize_subtree_test summarize_subtree_test.cpp)
target_link_libraries(setr_maintain_summarize_subtree_test PRIVATE setr_maintain)
set_target_properties(setr_maintain_summarize_subtree_test PROPERTIES
    OUTPUT_NAME "setr-maintain-summarize-subtree-test")
setr_configure_target(setr_maintain_summarize_subtree_test)
target_include_directories(setr_maintain_summarize_subtree_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_summarize_subtree_test)

# The slice 4f Leiden test is pure arithmetic over hand-built Graph fixtures —
# setr_maintain only, no store.
add_executable(setr_maintain_leiden_test leiden_test.cpp)
target_link_libraries(setr_maintain_leiden_test PRIVATE setr_maintain)
set_target_properties(setr_maintain_leiden_test PROPERTIES
    OUTPUT_NAME "setr-maintain-leiden-test")
setr_configure_target(setr_maintain_leiden_test)
target_include_directories(setr_maintain_leiden_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_leiden_test)

# The slice 4f build_tree test follows the insert_leaf persistence pattern: pure
# arithmetic + fake embedder/LLM doubles, with the build's inside persistence driving
# the REAL SqliteTreeStore against a temp file — hence setr_maintain +
# setr_store.
add_executable(setr_maintain_build_tree_test build_tree_test.cpp)
target_link_libraries(setr_maintain_build_tree_test PRIVATE
    setr_maintain setr_store)
set_target_properties(setr_maintain_build_tree_test PROPERTIES
    OUTPUT_NAME "setr-maintain-build-tree-test")
setr_configure_target(setr_maintain_build_tree_test)
target_include_directories(setr_maintain_build_tree_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_build_tree_test)

# The Phase 2 ThreadPool test is a pure std::thread exercise of the lazy
# worker pool — setr_maintain + Threads only, no store, no LLM.
add_executable(setr_maintain_thread_pool_test thread_pool_test.cpp)
target_link_libraries(setr_maintain_thread_pool_test PRIVATE
    setr_maintain Threads::Threads)
set_target_properties(setr_maintain_thread_pool_test PROPERTIES
    OUTPUT_NAME "setr-maintain-thread-pool-test")
setr_configure_target(setr_maintain_thread_pool_test)
target_include_directories(setr_maintain_thread_pool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_thread_pool_test)

# The ADR-0021 whole-tree fidelity re-summarization leg (Phase 3): the
# fidelity-leg gate, leaf-parent handling, per-node error isolation, and the
# stale-ancestor case. Pure arithmetic + fake embedder/LLM doubles —
# setr_maintain only, no store.
add_executable(setr_maintain_fidelity_pass_test fidelity_pass_test.cpp)
target_link_libraries(setr_maintain_fidelity_pass_test PRIVATE setr_maintain)
set_target_properties(setr_maintain_fidelity_pass_test PROPERTIES
    OUTPUT_NAME "setr-maintain-fidelity-pass-test")
setr_configure_target(setr_maintain_fidelity_pass_test)
target_include_directories(setr_maintain_fidelity_pass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_fidelity_pass_test)

# The ADR-0021 cluster_hierarchy primitive test (Phase 1 follow-up): the shared
# multi-level clustering loop's partition equality with build_tree and the
# root-clobber regression guard. Pure arithmetic + fake doubles — setr_maintain
# only, no store.
add_executable(setr_maintain_cluster_hierarchy_test cluster_hierarchy_test.cpp)
target_link_libraries(setr_maintain_cluster_hierarchy_test PRIVATE setr_maintain)
set_target_properties(setr_maintain_cluster_hierarchy_test PROPERTIES
    OUTPUT_NAME "setr-maintain-cluster-hierarchy-test")
setr_configure_target(setr_maintain_cluster_hierarchy_test)
target_include_directories(setr_maintain_cluster_hierarchy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_cluster_hierarchy_test)

# The ADR-0021 maintenance-pass test (host-facing pass layer): the clean-state
# baseline refresh (the pass gates on the stored clean-state baselines), the
# 4-phase drain pass
# (run_maintenance_pass) with per-node error isolation and a single end-of-pass
# save, the trigger_maintain convenience (no pre-refresh), and the ADR-0021
# acceptance test (greedy-insert drift -> rebuild partition equals
# cluster_hierarchy). Persistence cases link the REAL SqliteTreeStore (setr_store)
# against a temp file; the rest are pure arithmetic + fake doubles.
add_executable(setr_maintain_maintenance_pass_test maintenance_pass_test.cpp)
target_link_libraries(setr_maintain_maintenance_pass_test PRIVATE
    setr_maintain setr_store)
set_target_properties(setr_maintain_maintenance_pass_test PROPERTIES
    OUTPUT_NAME "setr-maintain-maintenance-pass-test")
setr_configure_target(setr_maintain_maintenance_pass_test)
target_include_directories(setr_maintain_maintenance_pass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
setr_add_test(setr_maintain_maintenance_pass_test)

# The ADR-0023 incremental HIT-oracle rebuild test (G1 patching, HierarchyState
# oracle, faithfulness-gated reuse) — replaces component_rebuild_test (now git-rm'd).
add_executable(setr_maintain_incremental_rebuild_test incremental_rebuild_test.cpp)
target_link_libraries(setr_maintain_incremental_rebuild_test PRIVATE setr_maintain setr_store)
set_target_properties(setr_maintain_incremental_rebuild_test PROPERTIES
    OUTPUT_NAME "setr-maintain-incremental-rebuild-test")
setr_configure_target(setr_maintain_incremental_rebuild_test)
target_include_directories(setr_maintain_incremental_rebuild_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../libs/maintain/src)
setr_add_test(setr_maintain_incremental_rebuild_test)
