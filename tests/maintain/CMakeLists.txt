# Maintain tests: TargetLLM interface + local OpenAI-compatible REST client (slice 4a),
# the deterministic insert_leaf maintenance API (slice 4b), the offset-aware
# summarize_subtree API (slice 4c), the RC4 maintainer state machine
# maintain_subtree (slice 4d, PART 1: gate, flatten, arity deferral, RC2 floor,
# guards), and the host-facing maintenance-pass layer (slice 4e: baseline refresh,
# run_maintenance_pass with per-node error isolation, and
# trigger_maintain). The OpenAiCompatibleLlm test exercises the real
# libcurl + JSON wire path against an in-process TCP mock server (loopback only, no
# subprocess, no external network), so it runs un-gated inside ctest. The mock server
# needs std::thread -> Threads. The insert_leaf and summarize_subtree tests are pure
# arithmetic + fake embedder/LLM doubles; the insert_leaf persistence case links the
# REAL SqliteTreeStore (setr_store) against a temp file, the summarize_subtree
# and maintain_subtree tests need no store at all.
find_package(Threads REQUIRED)

add_executable(setr_maintain_llm_test openai_compatible_llm_test.cpp)
target_link_libraries(setr_maintain_llm_test PRIVATE setr_maintain Threads::Threads)
set_target_properties(setr_maintain_llm_test PROPERTIES
    OUTPUT_NAME "setr-maintain-llm-test")
setr_configure_target(setr_maintain_llm_test)
target_include_directories(setr_maintain_llm_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME setr_maintain_llm_test COMMAND setr_maintain_llm_test)

add_executable(setr_maintain_insert_leaf_test insert_leaf_test.cpp)
target_link_libraries(setr_maintain_insert_leaf_test PRIVATE
    setr_maintain setr_store)
set_target_properties(setr_maintain_insert_leaf_test PROPERTIES
    OUTPUT_NAME "setr-maintain-insert-leaf-test")
setr_configure_target(setr_maintain_insert_leaf_test)
target_include_directories(setr_maintain_insert_leaf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME setr_maintain_insert_leaf_test COMMAND setr_maintain_insert_leaf_test)

# The offset-aware summarize_subtree test is pure arithmetic + fake doubles: it needs
# only setr_maintain (which PUBLIC-links setr_core) — no store.
add_executable(setr_maintain_summarize_subtree_test summarize_subtree_test.cpp)
target_link_libraries(setr_maintain_summarize_subtree_test PRIVATE setr_maintain)
set_target_properties(setr_maintain_summarize_subtree_test PROPERTIES
    OUTPUT_NAME "setr-maintain-summarize-subtree-test")
setr_configure_target(setr_maintain_summarize_subtree_test)
target_include_directories(setr_maintain_summarize_subtree_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME setr_maintain_summarize_subtree_test COMMAND
    setr_maintain_summarize_subtree_test)

# The slice 4f Leiden test is pure arithmetic over hand-built Graph fixtures —
# setr_maintain only, no store.
add_executable(setr_maintain_leiden_test leiden_test.cpp)
target_link_libraries(setr_maintain_leiden_test PRIVATE setr_maintain)
set_target_properties(setr_maintain_leiden_test PROPERTIES
    OUTPUT_NAME "setr-maintain-leiden-test")
setr_configure_target(setr_maintain_leiden_test)
target_include_directories(setr_maintain_leiden_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME setr_maintain_leiden_test COMMAND setr_maintain_leiden_test)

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
add_test(NAME setr_maintain_build_tree_test COMMAND setr_maintain_build_tree_test)

# The Phase 2 ThreadPool test is a pure std::thread exercise of the lazy
# worker pool — setr_maintain + Threads only, no store, no LLM.
add_executable(setr_maintain_thread_pool_test thread_pool_test.cpp)
target_link_libraries(setr_maintain_thread_pool_test PRIVATE
    setr_maintain Threads::Threads)
set_target_properties(setr_maintain_thread_pool_test PROPERTIES
    OUTPUT_NAME "setr-maintain-thread-pool-test")
setr_configure_target(setr_maintain_thread_pool_test)
target_include_directories(setr_maintain_thread_pool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME setr_maintain_thread_pool_test COMMAND
    setr_maintain_thread_pool_test)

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
add_test(NAME setr_maintain_fidelity_pass_test COMMAND
    setr_maintain_fidelity_pass_test)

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
add_test(NAME setr_maintain_cluster_hierarchy_test COMMAND
    setr_maintain_cluster_hierarchy_test)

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
add_test(NAME setr_maintain_maintenance_pass_test COMMAND
    setr_maintain_maintenance_pass_test)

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
add_test(NAME setr_maintain_incremental_rebuild_test COMMAND setr_maintain_incremental_rebuild_test)
