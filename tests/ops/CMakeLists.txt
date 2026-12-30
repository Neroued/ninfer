function(ninfer_add_ops_test target source)
  cmake_parse_arguments(ARG "" "" "LIBS" ${ARGN})
  add_executable(${target} ../unit_cpu/main.cpp ${source})
  target_link_libraries(${target} PRIVATE ${ARG_LIBS} ninfer_ops_test_support ninfer_gpu_internal ninfer::doctest)
  ninfer_gpu_library(${target})
  ninfer_apply_warnings(${target})
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES TIMEOUT 300 LABELS "gpu;ops")
endfunction()

if(TARGET ninfer_ops_linear)
  ninfer_add_ops_test(test_ops_linear linear/test_linear.cu
    LIBS ninfer_ops_linear ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_linear_pool linear/test_linear_pool.cu
    LIBS ninfer_ops_linear ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_grouped_linear linear/test_grouped_linear.cu
    LIBS ninfer_ops_linear ninfer_ops_weight_preparer)
endif()

if(TARGET ninfer_ops_base)
  ninfer_add_ops_test(test_ops_normalization base/test_normalization.cu
    LIBS ninfer_ops_base)
  ninfer_add_ops_test(test_ops_base_rope_kv base/test_base_rope_kv.cu
    LIBS ninfer_ops_base ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_unified_sampling base/test_unified_sampling.cu
    LIBS ninfer_ops_base)
  ninfer_add_ops_test(test_ops_base_decode base/test_base_decode.cu
    LIBS ninfer_ops_base)
  ninfer_add_ops_test(test_ops_base_markov base/test_base_markov.cu
    LIBS ninfer_ops_base)
  ninfer_add_ops_test(test_ops_vocoder base/test_vocoder_ops.cu
    LIBS ninfer_ops_base)
endif()

if(TARGET ninfer_ops_base AND TARGET ninfer_ops_linear)
  ninfer_add_ops_test(test_ops_base base/test_base_core.cu
    LIBS ninfer_ops_base ninfer_ops_linear ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_base_packet base/test_base_packet_interop.cu
    LIBS ninfer_ops_base ninfer_ops_linear ninfer_ops_weight_preparer)
endif()

if(TARGET ninfer_ops_attention)
  ninfer_add_ops_test(test_ops_attention_csa2_comp_idx attention/test_csa2_comp_idx.cu
    LIBS ninfer_ops_attention)
  ninfer_add_ops_test(test_ops_attention_kpool_mla attention/test_kpool_mla.cu
    LIBS ninfer_ops_attention)
  ninfer_add_ops_test(test_ops_attention_noncausal attention/test_attention_noncausal.cu
    LIBS ninfer_ops_attention)
  ninfer_add_ops_test(test_ops_attention_context_swa attention/test_attention_context_swa.cu
    LIBS ninfer_ops_attention)
  ninfer_add_ops_test(test_ops_attention_lse_merge attention/test_attention_lse_merge.cu
    LIBS ninfer_ops_attention)
  ninfer_add_ops_test(test_ops_attention_indexer attention/test_indexer.cu
    LIBS ninfer_ops_attention)
  ninfer_add_ops_test(test_ops_attention_qsa attention/test_qsa.cu
    LIBS ninfer_ops_attention)
  ninfer_add_ops_test(test_ops_attention_csa2_attn attention/test_csa2_attention.cu
    LIBS ninfer_ops_attention)
endif()

if(TARGET ninfer_ops_attention AND TARGET ninfer_ops_base)
  ninfer_add_ops_test(test_ops_attention_causal attention/test_attention_causal.cu
    LIBS ninfer_ops_attention ninfer_ops_base)
endif()

if(TARGET ninfer_ops_linear_attention)
  ninfer_add_ops_test(test_ops_linear_attention_causal_conv linear_attention/test_causal_conv.cu
    LIBS ninfer_ops_linear_attention)
  ninfer_add_ops_test(test_ops_linear_attention_gdn linear_attention/test_gdn.cu
    LIBS ninfer_ops_linear_attention)
  ninfer_add_ops_test(test_ops_linear_attention_kda linear_attention/test_kda.cu
    LIBS ninfer_ops_linear_attention)
endif()

if(TARGET ninfer_ops_residual)
  ninfer_add_ops_test(test_ops_residual_engram residual/test_engram.cu
    LIBS ninfer_ops_residual)
  ninfer_add_ops_test(test_ops_residual_mhc residual/test_mhc.cu
    LIBS ninfer_ops_residual ninfer_ops_linear ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_residual_dynamic_grouped_conv residual/test_dynamic_grouped_conv.cu
    LIBS ninfer_ops_residual)
  ninfer_add_ops_test(test_ops_residual_gated_residual residual/test_gated_residual.cu
    LIBS ninfer_ops_residual ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_residual_ple residual/test_ple.cu
    LIBS ninfer_ops_residual)
endif()

if(TARGET ninfer_ops_moe)
  ninfer_add_ops_test(test_ops_moe_routing moe/test_moe_routing.cu
    LIBS ninfer_ops_moe ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_moe_bf16_backend moe/test_moe_bf16_backend.cu
    LIBS ninfer_ops_moe ninfer_ops_weight_preparer ninfer_comm)
  ninfer_add_ops_test(test_ops_moe_int_and_cpu moe/test_moe_int_and_cpu.cu
    LIBS ninfer_ops_moe ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_moe_ep_wire moe/test_moe_ep_wire.cu
    LIBS ninfer_ops_moe ninfer_ops_weight_preparer)
endif()

if(TARGET ninfer_ops_moe AND TARGET ninfer_ops_linear)
  ninfer_add_ops_test(test_ops_moe_nvfp4 moe/test_moe_nvfp4.cu
    LIBS ninfer_ops_moe ninfer_ops_linear ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_moe_fp8 moe/test_moe_fp8.cu
    LIBS ninfer_ops_moe ninfer_ops_linear ninfer_ops_weight_preparer)
  ninfer_add_ops_test(test_ops_moe_exl3 moe/test_moe_exl3.cu
    LIBS ninfer_ops_moe ninfer_ops_linear ninfer_ops_weight_preparer)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/targets/${NINFER_TARGET}.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/targets/${NINFER_TARGET}.cmake")
endif()

if(TARGET ninfer_ops_moe)
  ninfer_add_ops_test(test_eplb_calibrator moe/test_eplb_calibrator.cu
    LIBS ninfer_eplb ninfer_ops_moe ninfer_ops_linear ninfer_ops_weight_preparer)
endif()
