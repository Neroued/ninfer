add_executable(ninfer_unit_cpu_test
  main.cpp
  test_json.cpp
  test_hash.cpp
  test_core_cpu_io.cpp)
target_link_libraries(ninfer_unit_cpu_test PRIVATE
  ninfer_base ninfer_io ninfer::doctest ninfer_xgrammar)
target_include_directories(ninfer_unit_cpu_test SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp")
ninfer_apply_warnings(ninfer_unit_cpu_test)

add_test(NAME unit_cpu COMMAND ninfer_unit_cpu_test)
set_tests_properties(unit_cpu PROPERTIES TIMEOUT 30)
