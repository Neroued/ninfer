function(ninfer_add_unit_test name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LIBS;DEFS;PRIVATE_INCLUDES" ${ARGN})
  add_executable(${name} main.cpp ${ARG_SOURCES})
  target_link_libraries(${name} PRIVATE ${ARG_LIBS} ninfer::doctest)
  if(ARG_DEFS)
    target_compile_definitions(${name} PRIVATE ${ARG_DEFS})
  endif()
  if(ARG_PRIVATE_INCLUDES)
    target_include_directories(${name} SYSTEM PRIVATE ${ARG_PRIVATE_INCLUDES})
  endif()
  ninfer_apply_warnings(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 30 LABELS "unit_cpu;fast")
endfunction()

ninfer_add_unit_test(test_core
  SOURCES test_core_l0.cpp test_json.cpp test_hash.cpp test_core_cpu_io.cpp
  LIBS ninfer_base ninfer_io ninfer_internal_containers
)

ninfer_add_unit_test(test_text
  SOURCES test_text_jinja.cpp test_text_grammar.cpp test_text_tokenizer.cpp
  LIBS ninfer_base ninfer_text ninfer_jinja ninfer_grammar
  DEFS NINFER_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)

ninfer_add_unit_test(test_context
  SOURCES test_context_packing.cpp test_context_store.cpp
  LIBS ninfer_base ninfer_context
)

ninfer_add_unit_test(test_model_contract
  SOURCES test_model_topology_sharding.cpp
  LIBS ninfer_base ninfer_context ninfer_model_contract
)

ninfer_add_unit_test(test_engine
  SOURCES test_engine_core.cpp test_engine_control_bus.cpp ../engine/test_pipeline.cpp
  LIBS ninfer_base ninfer_context ninfer_grammar ninfer_model_contract ninfer_engine ninfer_distributed
)

ninfer_add_unit_test(test_net_protocol
  SOURCES test_net_http_mux.cpp test_protocol.cpp
  LIBS ninfer_base ninfer_net ninfer_protocol
)

ninfer_add_unit_test(test_frontends
  SOURCES test_frontends.cpp "${PROJECT_SOURCE_DIR}/src/models/common/qwen/sampling_defaults.cpp"
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/src/models"
  LIBS ninfer_base ninfer_text ninfer_jinja ninfer_context ninfer_protocol ninfer_frontends
  DEFS NINFER_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)

ninfer_add_unit_test(test_frontend_grammar
  SOURCES test_frontend_grammar.cpp
  LIBS ninfer_base ninfer_text ninfer_jinja ninfer_context ninfer_protocol ninfer_frontends ninfer_frontend_grammar ninfer_grammar ninfer_engine
)

ninfer_add_unit_test(test_router
  SOURCES test_replica_router.cpp ../router/test_pipeline.cpp
  LIBS ninfer_base ninfer_context ninfer_replica_router
)

ninfer_add_unit_test(test_e2e
  SOURCES test_e2e_serve_router.cpp
  LIBS ninfer_base ninfer_net ninfer_protocol ninfer_frontends ninfer_replica_router ninfer_serve ninfer_router_service
)

ninfer_add_unit_test(test_weight_meta
  SOURCES test_weight_meta_arena.cpp "${PROJECT_SOURCE_DIR}/src/models/qwen4/ple/parameters.cpp" test_vision_output_pool.cpp "${PROJECT_SOURCE_DIR}/src/models/common/vision/output_pool.cpp" "${PROJECT_SOURCE_DIR}/src/models/common/memory_setup.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/dflash/pp_relay.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/qwen/vision/preprocessor.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/qwen/vision/media_cache.cpp"
          test_glm_vision.cpp
          "${PROJECT_SOURCE_DIR}/src/models/glm5next/vision/preprocessor_config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/glm5next/vision/preprocessor.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/glm5next/vision/media_cache.cpp"
  LIBS ninfer_base ninfer_io ninfer_context ninfer_weight_meta ninfer_model_contract ninfer_media ninfer_artifact ninfer_distributed
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/src/models"
)

ninfer_add_unit_test(test_artifact_cpu
  SOURCES test_artifact_cpu.cpp
  LIBS ninfer_base ninfer_io ninfer_weight_meta ninfer_model_contract ninfer_artifact
)

ninfer_add_unit_test(test_comm_registries
  SOURCES test_comm_registries.cpp
  LIBS ninfer_base ninfer_context ninfer_weight_meta ninfer_model_contract ninfer_comm
)

ninfer_add_unit_test(test_linear_common SOURCES test_linear_common.cpp LIBS ninfer_ops_test_support)

ninfer_add_unit_test(test_base_common
  SOURCES test_base_common.cpp
          "${PROJECT_SOURCE_DIR}/src/ops/targets/cpu-only/normalization/normalization.cpp"
  LIBS ninfer_ops_test_support
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/bench/ops/common"
)

ninfer_add_unit_test(test_attention_common SOURCES test_attention_common.cpp LIBS ninfer_ops_test_support)

ninfer_add_unit_test(test_linear_attention_common SOURCES test_linear_attention_common.cpp LIBS ninfer_ops_test_support)

ninfer_add_unit_test(test_moe_common SOURCES test_moe_common.cpp LIBS ninfer_ops_moe_cpu ninfer_ops_test_support)

ninfer_add_unit_test(test_residual_common SOURCES test_residual_common.cpp LIBS ninfer_ops_test_support)

ninfer_add_unit_test(test_dsv41_contracts
  SOURCES test_dsv41_contracts.cpp
  LIBS ninfer_base ninfer_context ninfer_artifact ninfer_ops_test_support
)

ninfer_add_unit_test(test_runtime
  SOURCES test_runtime.cpp
  LIBS ninfer_runtime ninfer_bench_stats
)

ninfer_add_unit_test(test_distributed_bootstrap
  SOURCES test_distributed_bootstrap.cpp test_media_transfer.cpp
  LIBS ninfer_distributed
)

ninfer_add_unit_test(test_decode_graph_suite
  SOURCES test_decode_graph_suite.cpp "${PROJECT_SOURCE_DIR}/src/models/common/decode_graph_suite.cpp"
  LIBS ninfer_base
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/src/models"
)

ninfer_add_unit_test(test_linear_cost_model
  SOURCES test_linear_cost_model.cpp
  LIBS ninfer_linear_cost_capi ninfer_weight_meta)

ninfer_add_unit_test(test_glm5next_foundation
  SOURCES test_glm5next_foundation.cpp
          "${PROJECT_SOURCE_DIR}/src/models/glm5next/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/glm5next/sharding.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/glm5next/context_schema.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/glm5next/vision/preprocessor_config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/dflash/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/memory_setup.cpp"
  LIBS ninfer_base ninfer_io ninfer_context ninfer_weight_meta ninfer_model_contract ninfer_artifact ninfer_ops_common
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/src/models"
)

# The Qwen sharding plans share the vision weight registrar with the GPU encoder.
# Link only the CPU planning functions from that translation unit.
target_sources(test_glm5next_foundation PRIVATE
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/sharding.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen4/sharding.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/common/qwen/vision/encoder.cpp")
set_source_files_properties("${PROJECT_SOURCE_DIR}/src/models/common/qwen/vision/encoder.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffunction-sections")
target_link_options(test_glm5next_foundation PRIVATE "-Wl,--gc-sections")

ninfer_add_unit_test(test_deepseek_frontend
  SOURCES test_deepseek_frontend.cpp
  LIBS ninfer_frontend_grammar
  DEFS NINFER_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)

ninfer_add_unit_test(test_exl3_slice
  SOURCES test_exl3_slice.cpp
  LIBS ninfer_base ninfer_artifact ninfer_weight_meta ninfer_ops_test_support
)

ninfer_add_unit_test(test_deepseek_v41_vision_preprocess
  SOURCES test_deepseek_v41_vision_preprocess.cpp
          "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/vision/preprocessor_config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/vision/preprocessor.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/vision/media_cache.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/vision/output_pool.cpp"
  LIBS ninfer_base ninfer_text ninfer_context ninfer_model_contract ninfer_media JPEG::JPEG PNG::PNG
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/src/models"
)

ninfer_add_unit_test(test_engram_storage
  SOURCES test_engram_storage.cpp
          "${PROJECT_SOURCE_DIR}/src/models/common/engram/hash.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/engram/disk_table.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/engram/host_table.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/engram/staging.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/common/engram/pipeline.cpp"
  LIBS ninfer_io ninfer_artifact ninfer_internal_containers ninfer_model_contract ninfer_ops_common
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/src/models"
)

ninfer_add_unit_test(test_parallel_weight_eplb_slots
  SOURCES test_parallel_weight_eplb_slots.cpp
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/src/models"
  LIBS ninfer_artifact ninfer_weight_meta ninfer_model_contract
)

ninfer_add_unit_test(test_eplb_planner
  SOURCES test_eplb_planner.cpp
  LIBS ninfer_eplb_core
)

ninfer_add_unit_test(test_eplb_runtime_lockstep
  SOURCES test_eplb_runtime_lockstep.cpp
  LIBS ninfer_eplb
)
