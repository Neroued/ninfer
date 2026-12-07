add_executable(ninfer_unit_cpu_test
  main.cpp
  test_json.cpp
  test_hash.cpp
  test_core_cpu_io.cpp
  test_text_jinja.cpp
  test_text_grammar.cpp
  test_text_tokenizer.cpp
  test_context_packing.cpp
  test_context_store.cpp
  test_model_topology_sharding.cpp
  test_engine_core.cpp
  test_engine_control_bus.cpp
  test_net_http_mux.cpp
  test_protocol.cpp
  test_frontends.cpp
  test_replica_router.cpp
  test_e2e_serve_router.cpp)
target_link_libraries(ninfer_unit_cpu_test PRIVATE
  ninfer_base ninfer_io ninfer_text ninfer_jinja ninfer_grammar ninfer_context ninfer_model_contract ninfer_engine ninfer_net ninfer_protocol ninfer_frontends ninfer_replica_router ninfer_serve ninfer_router_service
  ninfer::doctest ninfer_xgrammar ninfer_llama_jinja)
target_compile_definitions(ninfer_unit_cpu_test PRIVATE
  NINFER_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
target_include_directories(ninfer_unit_cpu_test SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp")
ninfer_apply_warnings(ninfer_unit_cpu_test)

add_test(NAME unit_cpu COMMAND ninfer_unit_cpu_test)
set_tests_properties(unit_cpu PROPERTIES TIMEOUT 30)
