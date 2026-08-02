# Playground app — a self-contained smoke test of the core slice. Moved from the
# retired src/main.cpp.
add_executable(tree_rag_playground main.cpp)

target_link_libraries(tree_rag_playground PRIVATE tree_rag_core)

# Hyphen in binary name, underscore in CMake target name.
set_target_properties(tree_rag_playground PROPERTIES OUTPUT_NAME "tree-rag-playground")

tree_rag_configure_target(tree_rag_playground)
