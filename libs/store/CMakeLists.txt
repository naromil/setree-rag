# tree_rag_store — SQLite-backed TreeStore (the OFFLINE / maintenance persistence side,
# ADR-0007 §4). Links core (for the abstract TreeStore interface + Tree/Node) and
# libsqlite3. The online/offline seam is preserved: core stays dependency-free and
# only this library binds to SQLite.
#
# SQLite integration: no CMake config module ships with Arch's `sqlite` package, so
# we use pkg-config's IMPORTED_TARGET (SQLITE3::SQLITE3), which resolves the header
# and library cleanly rather than hard-coding link flags.
find_package(PkgConfig REQUIRED)
pkg_check_modules(SQLITE3 REQUIRED IMPORTED_TARGET sqlite3)

add_library(tree_rag_store STATIC
    src/sqlite_tree_store.cpp
)

target_include_directories(tree_rag_store PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(tree_rag_store PUBLIC tree_rag_core PkgConfig::SQLITE3)

tree_rag_configure_target(tree_rag_store)
