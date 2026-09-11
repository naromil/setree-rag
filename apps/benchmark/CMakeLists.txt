# setr-benchmark — the E15 benchmark harness (slice E15). An apps-side
# wiring point (ADR-0007 §4): binds the concrete OnnxEmbedder, SqliteTreeStore,
# and the Target LLM (deterministic StubLlm, or OpenAiCompatibleLlm on
# --llm-base-url) to core::retrieve/assemble_context and maintain::build_tree,
# then drives the per-size ladder that decides when exact kNN becomes
# HNSW-mandatory (future-work item 15). No new dependencies: hand-rolled CLI,
# std::thread VmRSS sampler, CSV via ofstream.
add_executable(setr_benchmark
    main.cpp
    corpus.cpp
    stub_llm.cpp
    memory_probe.cpp
)

target_link_libraries(setr_benchmark PRIVATE
    setr_core
    setr_embed
    setr_store
    setr_maintain
)

# Hyphen in binary name, underscore in CMake target name (mirrors the playground).
set_target_properties(setr_benchmark PROPERTIES OUTPUT_NAME "setr-benchmark")

setr_configure_target(setr_benchmark)

# --- ctest smoke target (Phase 3) ---
# --smoke runs the tiny ladder (100, 200) over a generated adversarial corpus
# into a per-run tmpdir that is trap-cleaned on exit, so a killed run never
# poisons future smokes (mirrors the benchmark corpus fetch atomic rename).
# When the model asset is absent the app exits 77 → SKIP_RETURN_CODE 77
# (mirrors tests/embed/onnx_smoke wiring), so asset-less CI stays green;
# TIMEOUT is taken from SETR_TEST_TIMEOUT (the single definition in the root
# CMakeLists) and guards the embed + build phases on slow machines.
#
# Registered DIRECTLY, not through setr_add_test: the command is a `bash -c`
# script, and routing it through a function argument would re-split the
# semicolon-separated script on `;` (ARGN is a list), silently reducing the test
# to a no-op. Only the TIMEOUT value is shared.
add_test(
    NAME setr_benchmark_smoke
    COMMAND bash -c
            "tmp=$(mktemp -d \"${CMAKE_CURRENT_BINARY_DIR}/smoke-out.XXXXXX\"); trap 'rm -rf \"$tmp\"' EXIT; \"$1\" --smoke --generate 300 --out \"$tmp\""
            bash "$<TARGET_FILE:setr_benchmark>")
set_tests_properties(setr_benchmark_smoke PROPERTIES TIMEOUT ${SETR_TEST_TIMEOUT}
                                                SKIP_RETURN_CODE 77)
