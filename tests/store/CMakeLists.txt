# Store tests (slice 2): SQLite-backed SqliteTreeStore round-trips on a real
# temp file (not :memory:) so on-disk serialization is genuinely exercised —
# including a durability round-trip across a fresh connection.
add_executable(setr_store_test sqlite_tree_store_test.cpp)
target_link_libraries(setr_store_test PRIVATE setr_store)
set_target_properties(setr_store_test PROPERTIES
    OUTPUT_NAME "setr-store-test")
setr_configure_target(setr_store_test)
add_test(NAME setr_store_test COMMAND setr_store_test)
