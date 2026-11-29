if(NINFER_BUILD_ENGINE)
  if(NINFER_ENABLE_DISTRIBUTED)
    ninfer_add_test(ninfer_cluster_topology_test
      SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cluster_topology.cpp"
      LIBRARIES ninfer_distributed_wire)
    target_compile_definitions(ninfer_cluster_topology_test PRIVATE NINFER_ENABLE_DISTRIBUTED=1)
  else()
    ninfer_add_test(ninfer_cluster_topology_test
      SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cluster_topology.cpp"
      LIBRARIES ninfer_deployment)
    target_compile_definitions(ninfer_cluster_topology_test PRIVATE NINFER_ENABLE_DISTRIBUTED=0)
  endif()
endif()

if(NINFER_ENABLE_DISTRIBUTED AND NINFER_BUILD_ENGINE)
  ninfer_add_test(ninfer_transport_supervisor_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_transport_supervisor.cpp"
    LIBRARIES ninfer_distributed_control)
  ninfer_add_test(ninfer_shm_control_channel_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shm_control_channel.cpp"
    LIBRARIES ninfer_distributed_control ninfer_product_config)
  set_tests_properties(ninfer_shm_control_channel_test PROPERTIES TIMEOUT 30)
  ninfer_add_test(ninfer_pd_transfer_plane_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pd_transfer_plane.cpp"
    LIBRARIES ninfer_runtime_support)
  set_tests_properties(ninfer_pd_transfer_plane_test PROPERTIES TIMEOUT 30)
  ninfer_add_test(ninfer_hol_free_protocol_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hol_free_protocol.cpp"
    LIBRARIES ninfer_runtime_distributed)
  ninfer_add_test(ninfer_domain_cluster_e2e_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_domain_cluster_e2e.cpp"
    LIBRARIES ninfer_runtime_distributed)
  ninfer_add_test(ninfer_distributed_protocol_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_protocol.cpp"
    LIBRARIES ninfer_runtime_distributed ninfer_model_control)
  # Explicit deployment is required; ordinary CTest does not launch remote processes.
  add_executable(ninfer_distributed_execution_test "${CMAKE_CURRENT_LIST_DIR}/test_execution.cpp")
  ninfer_internal_includes(ninfer_distributed_execution_test)
  target_link_libraries(ninfer_distributed_execution_test PRIVATE
    ninfer_runtime_distributed ninfer_model_execution ninfer_product_config)
  add_executable(ninfer_distributed_model_preparation_test "${CMAKE_CURRENT_LIST_DIR}/test_model_preparation.cpp")
  ninfer_internal_includes(ninfer_distributed_model_preparation_test)
  target_link_libraries(ninfer_distributed_model_preparation_test PRIVATE
    ninfer_model_execution ninfer_product_config ninfer_runtime_distributed)
endif()
