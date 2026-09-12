# Core unit/regression tests — a zero-dependency assert-based harness (Major #2).
# No third-party framework is vendored; each regression case is a real programmatic
# check via asserts inside `core/main.cpp`. Registered with ctest via `add_test`.
add_executable(setr_core_test core/main.cpp)

target_link_libraries(setr_core_test PRIVATE setr_core)

# Hyphen in binary name, underscore in CMake target name (mirrors the playground).
set_target_properties(setr_core_test PROPERTIES OUTPUT_NAME "setr-core-test")

setr_configure_target(setr_core_test)

setr_add_test(setr_core_test)

# Embed tests (slice 3): WordPiece tokenizer golden tests + gated OnnxEmbedder smoke.
add_subdirectory(embed)

# Store tests (slice 2): SQLite-backed SqliteTreeStore round-trips on a temp file.
add_subdirectory(store)

# Maintain tests (slice 4a): TargetLLM interface + OpenAI-compatible REST client
# against an in-process TCP mock server.
add_subdirectory(maintain)

# Engine tests (Phase 4): the C++ engine seams of apps/server/native —
# the eight-op surface (tools_test.cpp), the startup config loader
# (config_test.cpp) and the C-ABI suite (engine_api_test.cpp), each compiling
# the app seam source directly (ADR-0007 keeps wiring app-side). The JSON-RPC
# protocol coverage moved to the bun tests.
add_subdirectory(engine)

