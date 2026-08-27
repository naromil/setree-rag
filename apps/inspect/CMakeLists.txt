find_package(PkgConfig REQUIRED)
pkg_check_modules(NLOHMANN_JSON REQUIRED IMPORTED_TARGET nlohmann_json)
# Host mode (Phase 2) serves HTTP over POSIX sockets with thread-per-connection
# handlers -> std::thread.
find_package(Threads REQUIRED)
add_executable(setr_inspect main.cpp inspect.cpp host.cpp text_utils.cpp)
target_link_libraries(setr_inspect PRIVATE
    setr_core setr_store PkgConfig::NLOHMANN_JSON Threads::Threads)
set_target_properties(setr_inspect PROPERTIES OUTPUT_NAME "setr-inspect")
setr_configure_target(setr_inspect)
