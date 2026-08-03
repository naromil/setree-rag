# tree_rag_maintain — the OFFLINE maintenance surface (ADR-0007 §3 §4). The TargetLLM
# abstract interface + concrete local OpenAI-compatible REST client (slice 4a), and the
# deterministic insert_leaf maintenance API (slice 4b) — the no-LLM, pure-arithmetic
# synchronous insertion path (ADR-0004 §3a, ADR-0007 §9). insert_leaf depends only on
# core's abstract Embedder/TreeStore interfaces (the concrete store is injected by the
# caller), so just as tree_rag_store binds libsqlite3, this library binds libcurl
# (transport) and nlohmann/json (wire format) — the online/offline seam stays intact
# because tree_rag_core never links these.
#
# Dependencies found via pkg-config (verified on this system: `libcurl`, `nlohmann_json`
# both present). No hard-coded include paths.
find_package(PkgConfig REQUIRED)
pkg_check_modules(CURL REQUIRED IMPORTED_TARGET libcurl)
pkg_check_modules(NLOHMANN_JSON REQUIRED IMPORTED_TARGET nlohmann_json)

add_library(tree_rag_maintain STATIC
    src/insert_leaf.cpp
    src/openai_compatible_llm.cpp
)

target_include_directories(tree_rag_maintain PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Links core (ADR-0007 §3 requires maintain -> core). The concrete store/embedder stay
# OUT of maintain's link line on purpose: insert_leaf works against core's abstract
# Embedder/TreeStore interfaces, and the caller injects the concrete SqliteTreeStore
# (tree_rag_store) — so maintain remains free of libsqlite3/ONNX while the offline
# seam stays linker-enforced.
target_link_libraries(tree_rag_maintain PUBLIC
    tree_rag_core
    PkgConfig::CURL
    PkgConfig::NLOHMANN_JSON
)

tree_rag_configure_target(tree_rag_maintain)
