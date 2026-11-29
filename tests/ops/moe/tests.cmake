ninfer_add_op_test(ninfer_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/test_weights.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/fixture.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/test_complete.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/test_route.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/test_routed.cpp"
  LIBRARIES ninfer_ops)

if(NINFER_TARGET STREQUAL "rtx5090")
  ninfer_add_op_test(ninfer_moe_softcap_test
    PROCESSORS 2 COST 100
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_softcap.cpp"
    LIBRARIES ninfer_ops)

  ninfer_add_op_test(ninfer_moe_mixed_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mixed.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/fixture.cpp"
    LIBRARIES ninfer_ops ninfer_cpu_executor)

  ninfer_add_op_test(ninfer_moe_cpu_groupwise_int_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_groupwise_int.cpp"
    LIBRARIES ninfer_moe_cpu ninfer_cpu_executor)
  set_tests_properties(ninfer_moe_cpu_groupwise_int_test PROPERTIES
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" RESOURCE_LOCK cpu_team)

  ninfer_add_op_test(ninfer_moe_cpu_nvfp4_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_nvfp4.cpp"
    LIBRARIES ninfer_moe_cpu ninfer_cpu_executor)
  set_tests_properties(ninfer_moe_cpu_nvfp4_test PROPERTIES
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" RESOURCE_LOCK cpu_team)

  # Qualify every compiled arithmetic route through the public CPU entry. Restricted
  # dispatch belongs only to these test archives, never to the production interface.
  get_target_property(moe_cpu_sources ninfer_moe_cpu SOURCES)
  foreach(isa IN ITEMS avx2 fma)
    add_library(ninfer_moe_cpu_${isa}_qualification STATIC ${moe_cpu_sources})
    ninfer_internal_includes(ninfer_moe_cpu_${isa}_qualification)
    string(TOUPPER ${isa} isa_upper)
    target_compile_definitions(ninfer_moe_cpu_${isa}_qualification PRIVATE
      NINFER_MOE_CPU_${isa_upper}_ONLY)
    target_link_libraries(ninfer_moe_cpu_${isa}_qualification
      PUBLIC ninfer_core
      PRIVATE ninfer_cpu_executor ninfer_moe_cpu_avx2 ninfer_moe_cpu_avx512 ninfer_moe_cpu_avx512_bf16)
    ninfer_add_op_test(ninfer_moe_cpu_groupwise_int_${isa}_test
      SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_groupwise_int.cpp"
      LIBRARIES ninfer_moe_cpu_${isa}_qualification ninfer_cpu_executor)
    set_tests_properties(ninfer_moe_cpu_groupwise_int_${isa}_test PROPERTIES
      ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" RESOURCE_LOCK cpu_team)
    ninfer_add_op_test(ninfer_moe_cpu_nvfp4_${isa}_test
      SOURCES "${CMAKE_CURRENT_LIST_DIR}/cpu/test_nvfp4.cpp"
      LIBRARIES ninfer_moe_cpu_${isa}_qualification ninfer_cpu_executor)
    set_tests_properties(ninfer_moe_cpu_nvfp4_${isa}_test PROPERTIES
      ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" RESOURCE_LOCK cpu_team)
  endforeach()
endif()

ninfer_add_op_test(ninfer_moe_block_scaled_test
  PROCESSORS 2 COST 75
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_block_scaled.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_moe_ep_test
  PROCESSORS 2 COST 100
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ep.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ep_fixture.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_moe_grouped_expert_test
  PROCESSORS 2 COST 80
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_grouped_expert_swiglu.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/ep_fixture.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_distributed_moe_ep_test
  PROCESSORS 2 COST 80
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_distributed_moe_ep.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/ep_fixture.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/ep_l2_sim.cu"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_sigmoid_route_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sigmoid_route.cpp"
  LIBRARIES ninfer_ops ninfer_linear_test_support)
if(NINFER_TARGET STREQUAL "dgx_spark")
  ninfer_add_op_test(ninfer_moe_tp2_test
    PROCESSORS 2 COST 100
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tp2.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/tp2_fixture.cu"
            "${CMAKE_CURRENT_LIST_DIR}/tp2_oracle.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/native_fixture.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/native_artifact.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/test_native.cpp"
    LIBRARIES ninfer_ops ninfer_artifact)
  ninfer_add_op_test(ninfer_swiglu_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_swiglu.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/test_swiglu_bf16.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/test_swiglu_fp8.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/test_swiglu_q8.cpp"
    LIBRARIES ninfer_ops ninfer_linear_test_support)
  ninfer_add_op_test(ninfer_moe_clamped_ep_test
    PROCESSORS 2 COST 90
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_clamped_ep.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/clamped_ep_fixture.cpp"
    LIBRARIES ninfer_ops)
  ninfer_add_op_test(ninfer_sigmoid_moe_test
    PROCESSORS 2 COST 90
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sigmoid_moe.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/clamped_ep_fixture.cpp"
    LIBRARIES ninfer_ops ninfer_linear_test_support)
endif()
