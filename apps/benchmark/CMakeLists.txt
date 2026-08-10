# tree-rag-benchmark — the E15 benchmark harness (slice E15). An apps-side
# wiring point (ADR-0007 §4): binds the concrete OnnxEmbedder, SqliteTreeStore,
# and the Target LLM (deterministic StubLlm, or OpenAiCompatibleLlm on
# --llm-base-url) to core::retrieve/assemble_context and maintain::build_tree,
# then drives the per-size ladder that decides when exact kNN becomes
# HNSW-mandatory (future-work item 15). No new dependencies: hand-rolled CLI,
# std::thread VmRSS sampler, CSV via ofstream.
add_executable(tree_rag_benchmark
    main.cpp
    corpus.cpp
    stub_llm.cpp
    memory_probe.cpp
)

target_link_libraries(tree_rag_benchmark PRIVATE
    tree_rag_core
    tree_rag_embed
    tree_rag_store
    tree_rag_maintain
)

# Hyphen in binary name, underscore in CMake target name (mirrors the playground).
set_target_properties(tree_rag_benchmark PROPERTIES OUTPUT_NAME "tree-rag-benchmark")

tree_rag_configure_target(tree_rag_benchmark)

# --- ctest smoke target (Phase 3) ---
# --smoke runs the tiny ladder (100, 200) over a generated adversarial corpus
# into a per-config out dir that the app itself removes at exit (smoke-out never
# litters the build tree). When the model asset is absent the app exits 77 →
# SKIP_RETURN_CODE 77 (mirrors tests/embed/onnx_smoke wiring), so asset-less CI
# stays green; TIMEOUT 300 guards the embed + build phases on slow machines.
add_test(NAME tree_rag_benchmark_smoke
         COMMAND tree-rag-benchmark --smoke --generate 300
                 --out "${CMAKE_CURRENT_BINARY_DIR}/smoke-out")
set_tests_properties(tree_rag_benchmark_smoke PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 300)
