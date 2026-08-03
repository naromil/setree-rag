# Maintain tests: TargetLLM interface + local OpenAI-compatible REST client (slice 4a),
# the deterministic insert_leaf maintenance API (slice 4b), and the offset-aware
# summarize_subtree API (slice 4c). The OpenAiCompatibleLlm test exercises the real
# libcurl + JSON wire path against an in-process TCP mock server (loopback only, no
# subprocess, no external network), so it runs un-gated inside ctest. The mock server
# needs std::thread -> Threads. The insert_leaf and summarize_subtree tests are pure
# arithmetic + fake embedder/LLM doubles; the insert_leaf persistence case links the
# REAL SqliteTreeStore (tree_rag_store) against a temp file, the summarize_subtree
# test needs no store at all.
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
