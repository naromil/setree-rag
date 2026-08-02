# Playground app — a self-contained smoke test of the core slice. Moved from the
# retired src/main.cpp. Links the concrete embedder (libs/embed) so it can also
# demo the real all-MiniLM-L6-v2 model when present (gated gracefully at runtime).
add_executable(tree_rag_playground main.cpp)

target_link_libraries(tree_rag_playground PRIVATE tree_rag_core tree_rag_embed)

# Hyphen in binary name, underscore in CMake target name.
set_target_properties(tree_rag_playground PROPERTIES OUTPUT_NAME "tree-rag-playground")

tree_rag_configure_target(tree_rag_playground)
