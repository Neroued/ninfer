set(NINFER_CUDA_SAMPLING_SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/markov.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sampling.cu"
  "${CMAKE_CURRENT_LIST_DIR}/unified_sampling.cu"
)

# SamplingRowDesc's shared predicates are pure constexpr functions in the public contract.
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/unified_sampling.cu"
  PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
