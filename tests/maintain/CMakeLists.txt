# Maintain tests: TargetLLM interface + local OpenAI-compatible REST client (slice 4a),
# the deterministic insert_leaf maintenance API (slice 4b), the offset-aware
# summarize_subtree API (slice 4c), the RC4 maintainer state machine
# maintain_subtree (slice 4d, PART 1: gate, flatten, arity deferral, RC2 floor,
# guards), and the host-facing maintenance-pass layer (slice 4e: baseline refresh,
# due_for_maintenance, run_maintenance_pass with per-node error isolation, and
# trigger_maintain). The OpenAiCompatibleLlm test exercises the real
# libcurl + JSON wire path against an in-process TCP mock server (loopback only, no
# subprocess, no external network), so it runs un-gated inside ctest. The mock server
# needs std::thread -> Threads. The insert_leaf and summarize_subtree tests are pure
# arithmetic + fake embedder/LLM doubles; the insert_leaf persistence case links the
# REAL SqliteTreeStore (tree_rag_store) against a temp file, the summarize_subtree
# and maintain_subtree tests need no store at all.
find_package(Threads REQUIRED)

add_executable(tree_rag_maintain_llm_test openai_compatible_llm_test.cpp)
target_link_libraries(tree_rag_maintain_llm_test PRIVATE tree_rag_maintain Threads::Threads)
set_target_properties(tree_rag_maintain_llm_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-llm-test")
tree_rag_configure_target(tree_rag_maintain_llm_test)
add_test(NAME tree_rag_maintain_llm_test COMMAND tree_rag_maintain_llm_test)

add_executable(tree_rag_maintain_insert_leaf_test insert_leaf_test.cpp)
target_link_libraries(tree_rag_maintain_insert_leaf_test PRIVATE
    tree_rag_maintain tree_rag_store)
set_target_properties(tree_rag_maintain_insert_leaf_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-insert-leaf-test")
tree_rag_configure_target(tree_rag_maintain_insert_leaf_test)
add_test(NAME tree_rag_maintain_insert_leaf_test COMMAND tree_rag_maintain_insert_leaf_test)

# The offset-aware summarize_subtree test is pure arithmetic + fake doubles: it needs
# only tree_rag_maintain (which PUBLIC-links tree_rag_core) — no store.
add_executable(tree_rag_maintain_summarize_subtree_test summarize_subtree_test.cpp)
target_link_libraries(tree_rag_maintain_summarize_subtree_test PRIVATE tree_rag_maintain)
set_target_properties(tree_rag_maintain_summarize_subtree_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-summarize-subtree-test")
tree_rag_configure_target(tree_rag_maintain_summarize_subtree_test)
add_test(NAME tree_rag_maintain_summarize_subtree_test COMMAND
    tree_rag_maintain_summarize_subtree_test)

# The RC4 maintainer state-machine test (slice 4d) is the same pattern — pure
# arithmetic + fake embedder/LLM doubles, tree_rag_maintain only, no store. PART 2
# (regroup + sweep groups G4/G4b/G4c/G4d/G4e/G6) appends to the SAME test source.
add_executable(tree_rag_maintain_maintain_subtree_test maintain_subtree_test.cpp)
target_link_libraries(tree_rag_maintain_maintain_subtree_test PRIVATE tree_rag_maintain)
set_target_properties(tree_rag_maintain_maintain_subtree_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-maintain-subtree-test")
tree_rag_configure_target(tree_rag_maintain_maintain_subtree_test)
add_test(NAME tree_rag_maintain_maintain_subtree_test COMMAND
    tree_rag_maintain_maintain_subtree_test)

# The slice 4e host-facing pass test follows the insert_leaf pattern: pure arithmetic
# + fake doubles, with the persistence cases (baseline medians, end-of-pass save,
# trigger_maintain round-trip) driving the REAL SqliteTreeStore against a temp file —
# hence tree_rag_maintain + tree_rag_store.
add_executable(tree_rag_maintain_maintenance_pass_test maintenance_pass_test.cpp)
target_link_libraries(tree_rag_maintain_maintenance_pass_test PRIVATE
    tree_rag_maintain tree_rag_store)
set_target_properties(tree_rag_maintain_maintenance_pass_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-maintenance-pass-test")
tree_rag_configure_target(tree_rag_maintain_maintenance_pass_test)
add_test(NAME tree_rag_maintain_maintenance_pass_test COMMAND
    tree_rag_maintain_maintenance_pass_test)

# The slice 4f Leiden test is pure arithmetic over hand-built Graph fixtures —
# tree_rag_maintain only, no store.
add_executable(tree_rag_maintain_leiden_test leiden_test.cpp)
target_link_libraries(tree_rag_maintain_leiden_test PRIVATE tree_rag_maintain)
set_target_properties(tree_rag_maintain_leiden_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-leiden-test")
tree_rag_configure_target(tree_rag_maintain_leiden_test)
add_test(NAME tree_rag_maintain_leiden_test COMMAND tree_rag_maintain_leiden_test)

# The slice 4f build_tree test follows the insert_leaf persistence pattern: pure
# arithmetic + fake embedder/LLM doubles, with the build's inside persistence driving
# the REAL SqliteTreeStore against a temp file — hence tree_rag_maintain +
# tree_rag_store.
add_executable(tree_rag_maintain_build_tree_test build_tree_test.cpp)
target_link_libraries(tree_rag_maintain_build_tree_test PRIVATE
    tree_rag_maintain tree_rag_store)
set_target_properties(tree_rag_maintain_build_tree_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-build-tree-test")
tree_rag_configure_target(tree_rag_maintain_build_tree_test)
add_test(NAME tree_rag_maintain_build_tree_test COMMAND tree_rag_maintain_build_tree_test)

# The Phase 2 ThreadPool test is a pure std::thread exercise of the lazy
# worker pool — tree_rag_maintain + Threads only, no store, no LLM.
add_executable(tree_rag_maintain_thread_pool_test thread_pool_test.cpp)
target_link_libraries(tree_rag_maintain_thread_pool_test PRIVATE
    tree_rag_maintain Threads::Threads)
set_target_properties(tree_rag_maintain_thread_pool_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-thread-pool-test")
tree_rag_configure_target(tree_rag_maintain_thread_pool_test)
add_test(NAME tree_rag_maintain_thread_pool_test COMMAND
    tree_rag_maintain_thread_pool_test)
