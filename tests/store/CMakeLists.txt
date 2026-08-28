# Store tests (slice 2): SQLite-backed SqliteTreeStore round-trips on a real
# temp file (not :memory:) so on-disk serialization is genuinely exercised —
# including a durability round-trip across a fresh connection.
# Note: sqlite_tree_store.hpp publicly includes maintain/hierarchy_state.hpp
# (fragile header coupling — HierarchyState ideally in core). Store's maintain
# include is PRIVATE, so dependents that use HierarchyState must depend on
# maintain explicitly. This test uses HierarchyState directly, so it links
# maintain for its headers.
add_executable(setr_store_test sqlite_tree_store_test.cpp)
target_link_libraries(setr_store_test PRIVATE setr_store setr_maintain)
set_target_properties(setr_store_test PROPERTIES
    OUTPUT_NAME "setr-store-test")
setr_configure_target(setr_store_test)
add_test(NAME setr_store_test COMMAND setr_store_test)
