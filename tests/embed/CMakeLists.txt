# Embed tests (slice 3).
#   * wordpiece_test — golden tokenizer tests, no model needed (always runs).
#   * onnx_smoke — full OnnxEmbedder test, SKIPped when the model file is absent
#     (SKIP_RETURN_CODE 77) so committed/CI state always passes without the asset.
#   * onnx_concurrency — dedicated concurrent-Run regression test (8 threads x 10
#     iterations on one shared embedder), also gated on the model (exit 77).
# All model-gated tests also hammer encode()/embed() from multiple std::threads
# (the concurrent thread-safety checks) -> Threads.
find_package(Threads REQUIRED)

# --- WordPiece tokenizer golden tests (deterministic, model-free) ---
add_executable(setr_embed_wordpiece_test wordpiece_test.cpp)
target_link_libraries(setr_embed_wordpiece_test PRIVATE setr_embed Threads::Threads)
set_target_properties(setr_embed_wordpiece_test PROPERTIES
    OUTPUT_NAME "setr-embed-wordpiece-test")
setr_configure_target(setr_embed_wordpiece_test)
add_test(NAME setr_embed_wordpiece_test COMMAND setr_embed_wordpiece_test)

# --- OnnxEmbedder smoke test (gated on model presence) ---
add_executable(setr_embed_onnx_smoke onnx_smoke.cpp)
target_link_libraries(setr_embed_onnx_smoke PRIVATE setr_embed Threads::Threads)
set_target_properties(setr_embed_onnx_smoke PROPERTIES
    OUTPUT_NAME "setr-embed-onnx-smoke")
setr_configure_target(setr_embed_onnx_smoke)
add_test(NAME setr_embed_onnx_smoke COMMAND setr_embed_onnx_smoke)
set_tests_properties(setr_embed_onnx_smoke PROPERTIES SKIP_RETURN_CODE 77)
# --- OnnxEmbedder concurrency regression test (gated on model presence) ---
add_executable(setr_embed_concurrency_test onnx_concurrency.cpp)
target_link_libraries(setr_embed_concurrency_test PRIVATE setr_embed Threads::Threads)
set_target_properties(setr_embed_concurrency_test PROPERTIES
    OUTPUT_NAME "setr-embed-concurrency-test")
setr_configure_target(setr_embed_concurrency_test)
add_test(NAME setr_embed_concurrency_test COMMAND setr_embed_concurrency_test)
set_tests_properties(setr_embed_concurrency_test PROPERTIES SKIP_RETURN_CODE 77)
