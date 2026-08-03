# Store tests (slice 2): SQLite-backed SqliteTreeStore round-trips on a real
# temp file (not :memory:) so on-disk serialization is genuinely exercised —
# including a durability round-trip across a fresh connection.
add_executable(tree_rag_store_test sqlite_tree_store_test.cpp)
target_link_libraries(tree_rag_store_test PRIVATE tree_rag_store)
set_target_properties(tree_rag_store_test PROPERTIES
    OUTPUT_NAME "tree-rag-store-test")
tree_rag_configure_target(tree_rag_store_test)
add_test(NAME tree_rag_store_test COMMAND tree_rag_store_test)
