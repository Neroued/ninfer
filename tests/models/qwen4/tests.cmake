add_executable(ninfer_ple_disk_table_test "${CMAKE_CURRENT_LIST_DIR}/ple/disk/test_table.cpp")
ninfer_test_includes(ninfer_ple_disk_table_test)
target_link_libraries(ninfer_ple_disk_table_test PRIVATE ninfer_model_loading)
add_test(NAME ninfer_ple_disk_table_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/ple/disk/test_table.py"
    $<TARGET_FILE:ninfer_ple_disk_table_test>)
set_tests_properties(ninfer_ple_disk_table_test PROPERTIES TIMEOUT 30)

add_executable(ninfer_ple_disk_prepare_test "${CMAKE_CURRENT_LIST_DIR}/ple/disk/test_prepare.cpp")
ninfer_test_includes(ninfer_ple_disk_prepare_test)
target_link_libraries(ninfer_ple_disk_prepare_test PRIVATE ninfer_model_execution)
ninfer_test_interpose(ninfer_ple_disk_prepare_test cudaEventRecord
  _ZN6ninfer24decode_nf4_row_validatedESt4spanIKSt4byteLm18446744073709551615EERKNS_10Nf4Bf16LutES0_ItLm18446744073709551615EE)
foreach(mode IN ITEMS host gpu resident)
  add_test(NAME ninfer_ple_disk_prepare_${mode}_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/ple/disk/test_prepare.py"
      $<TARGET_FILE:ninfer_ple_disk_prepare_test> --${mode})
  set_tests_properties(ninfer_ple_disk_prepare_${mode}_test PROPERTIES TIMEOUT 30)
endforeach()
set_tests_properties(ninfer_ple_disk_prepare_gpu_test PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(ninfer_ple_disk_prepare_host_test ninfer_ple_disk_prepare_resident_test
  PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

ninfer_add_test(ninfer_ple_upload_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/ple/test_upload.cpp"
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_ple_upload_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
ninfer_add_test(ninfer_qwen4_loading_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_real.cpp"
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_qwen4_loading_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")
ninfer_add_test(ninfer_qwen4_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES ninfer_model_loading)
ninfer_add_test(ninfer_qwen4_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state.cpp"
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_qwen4_state_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")
add_test(NAME ninfer_qwen4_state_layout_test COMMAND ninfer_qwen4_state_test --host)
set_tests_properties(ninfer_qwen4_state_layout_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")

add_executable(ninfer_qwen4_packed_prefill_test "${CMAKE_CURRENT_LIST_DIR}/test_packed_prefill.cpp")
ninfer_test_includes(ninfer_qwen4_packed_prefill_test)
target_link_libraries(ninfer_qwen4_packed_prefill_test PRIVATE ninfer_model_execution)
if(NINFER_ENABLE_DISTRIBUTED)
  target_compile_definitions(ninfer_qwen4_packed_prefill_test PRIVATE NINFER_ENABLE_DISTRIBUTED=1)
endif()
add_test(NAME ninfer_qwen4_packed_prefill_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_packed_prefill.py"
    $<TARGET_FILE:ninfer_qwen4_packed_prefill_test>)
set_tests_properties(ninfer_qwen4_packed_prefill_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=" TIMEOUT 30)

ninfer_add_test(ninfer_qwen4_reclaim_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reclaim_real.cpp"
  LIBRARIES ninfer_model_execution ninfer_model_loading ninfer_core)
set_tests_properties(ninfer_qwen4_reclaim_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")

ninfer_add_test(ninfer_qwen4_score_state_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_score_state_real.cpp"
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_qwen4_score_state_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")

ninfer_add_test(ninfer_qwen4_dynamic_speculation_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_speculation_real.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/dynamic_speculation/rounds.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/dynamic_speculation/history.cpp"
  LIBRARIES ninfer_engine ninfer_product_config ninfer_model_execution)
if(NINFER_ENABLE_DISTRIBUTED)
  target_compile_definitions(ninfer_qwen4_dynamic_speculation_real_test PRIVATE NINFER_ENABLE_DISTRIBUTED=1)
endif()
set_tests_properties(ninfer_qwen4_dynamic_speculation_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")

add_executable(ninfer_qwen4_exp_loading_test "${CMAKE_CURRENT_LIST_DIR}/test_family_loading.cpp")
ninfer_test_includes(ninfer_qwen4_exp_loading_test)
target_link_libraries(ninfer_qwen4_exp_loading_test PRIVATE ninfer_model_execution)
set(qwen4_family_tests exp exp-state)
if(NINFER_TARGET STREQUAL "rtx5090")
  list(APPEND qwen4_family_tests dense dense-gpu)
endif()
foreach(family IN ITEMS ${qwen4_family_tests})
  if(family STREQUAL "exp")
    set(family_test ninfer_qwen4_exp_loading_test)
  elseif(family STREQUAL "exp-state")
    set(family_test ninfer_qwen4_exp_state_test)
  else()
    set(family_test ninfer_${family}_qwen4_loading_test)
  endif()
  add_test(NAME ${family_test}
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_family_loading.py"
      $<TARGET_FILE:ninfer_qwen4_exp_loading_test> ${family})
endforeach()
set_tests_properties(ninfer_qwen4_exp_state_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu")
if(NINFER_TARGET STREQUAL "rtx5090")
  set_tests_properties(ninfer_dense-gpu_qwen4_loading_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu")
endif()

add_executable(ninfer_qwen4_graph_decision_real_test "${CMAKE_CURRENT_LIST_DIR}/test_graph_decision_real.cpp")
ninfer_test_includes(ninfer_qwen4_graph_decision_real_test)
target_link_libraries(ninfer_qwen4_graph_decision_real_test PRIVATE ninfer_engine)
foreach(mode IN ITEMS ordinary mtp)
  add_test(NAME ninfer_qwen4_graph_decision_${mode}_real_test COMMAND ninfer_qwen4_graph_decision_real_test ${mode})
  set_tests_properties(ninfer_qwen4_graph_decision_${mode}_real_test PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")
endforeach()

ninfer_add_test(ninfer_qwen4_dflash2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_real.cpp"
  LIBRARIES ninfer_engine)
set_tests_properties(ninfer_qwen4_dflash2_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")

add_executable(ninfer_qwen4_ngram_override_test "${CMAKE_CURRENT_LIST_DIR}/test_ngram_override.cpp")
ninfer_test_includes(ninfer_qwen4_ngram_override_test)
target_link_libraries(ninfer_qwen4_ngram_override_test PRIVATE ninfer_model_execution)
if(NINFER_ENABLE_DISTRIBUTED)
  target_compile_definitions(ninfer_qwen4_ngram_override_test PRIVATE NINFER_ENABLE_DISTRIBUTED=1)
endif()
add_test(NAME ninfer_qwen4_ngram_override_host_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_ngram_override.py"
    $<TARGET_FILE:ninfer_qwen4_ngram_override_test> --host)
set_tests_properties(ninfer_qwen4_ngram_override_host_test PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=" TIMEOUT 30)
add_test(NAME ninfer_qwen4_ngram_override_gpu_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_ngram_override.py"
    $<TARGET_FILE:ninfer_qwen4_ngram_override_test> --gpu)
set_tests_properties(ninfer_qwen4_ngram_override_gpu_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu" TIMEOUT 60)
