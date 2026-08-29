# bench-insert — insertion-only HIT incremental benchmark (no LLM)
# Wiring point: OnnxEmbedder + insert_leaf + incremental_rebuild + StubLlm(batch baseline)
# Deterministic, no network, reuses corpus reader from benchmark.
add_executable(setr_bench_insert
    main.cpp
    ../benchmark/corpus.cpp
    ../benchmark/stub_llm.cpp
)

target_include_directories(setr_bench_insert PRIVATE
    ../benchmark
)

target_link_libraries(setr_bench_insert PRIVATE
    setr_core
    setr_embed
    setr_store
    setr_maintain
)

set_target_properties(setr_bench_insert PROPERTIES OUTPUT_NAME "setr-bench-insert")

setr_configure_target(setr_bench_insert)
