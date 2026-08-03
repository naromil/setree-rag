# Maintain tests (slice 4a): TargetLLM interface + local OpenAI-compatible REST client.
# The OpenAiCompatibleLlm test exercises the real libcurl + JSON wire path against an
# in-process TCP mock server (loopback only, no subprocess, no external network), so
# it runs un-gated inside ctest. The mock server needs std::thread -> Threads.
find_package(Threads REQUIRED)

add_executable(tree_rag_maintain_llm_test openai_compatible_llm_test.cpp)
target_link_libraries(tree_rag_maintain_llm_test PRIVATE tree_rag_maintain Threads::Threads)
set_target_properties(tree_rag_maintain_llm_test PROPERTIES
    OUTPUT_NAME "tree-rag-maintain-llm-test")
tree_rag_configure_target(tree_rag_maintain_llm_test)
add_test(NAME tree_rag_maintain_llm_test COMMAND tree_rag_maintain_llm_test)
