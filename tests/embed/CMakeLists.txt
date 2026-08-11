# Embed tests (slice 3).
#   * wordpiece_test — golden tokenizer tests, no model needed (always runs).
#   * onnx_smoke — full OnnxEmbedder test, SKIPped when the model file is absent
#     (SKIP_RETURN_CODE 77) so committed/CI state always passes without the asset.
# Both tests also hammer encode()/embed() from multiple std::threads (the
# concurrent thread-safety checks) -> Threads.
find_package(Threads REQUIRED)

# --- WordPiece tokenizer golden tests (deterministic, model-free) ---
add_executable(tree_rag_embed_wordpiece_test wordpiece_test.cpp)
target_link_libraries(tree_rag_embed_wordpiece_test PRIVATE tree_rag_embed Threads::Threads)
set_target_properties(tree_rag_embed_wordpiece_test PROPERTIES
    OUTPUT_NAME "tree-rag-embed-wordpiece-test")
tree_rag_configure_target(tree_rag_embed_wordpiece_test)
add_test(NAME tree_rag_embed_wordpiece_test COMMAND tree_rag_embed_wordpiece_test)

# --- OnnxEmbedder smoke test (gated on model presence) ---
add_executable(tree_rag_embed_onnx_smoke onnx_smoke.cpp)
target_link_libraries(tree_rag_embed_onnx_smoke PRIVATE tree_rag_embed Threads::Threads)
set_target_properties(tree_rag_embed_onnx_smoke PROPERTIES
    OUTPUT_NAME "tree-rag-embed-onnx-smoke")
tree_rag_configure_target(tree_rag_embed_onnx_smoke)
add_test(NAME tree_rag_embed_onnx_smoke COMMAND tree_rag_embed_onnx_smoke)
set_tests_properties(tree_rag_embed_onnx_smoke PROPERTIES SKIP_RETURN_CODE 77)
