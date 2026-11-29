target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/selection.cu"
  "${CMAKE_CURRENT_LIST_DIR}/decision.cu"
  "${CMAKE_CURRENT_LIST_DIR}/candidate_path/entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/candidate_path/execute.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/candidate_path/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/token_counts.cu"
)

include("${CMAKE_CURRENT_LIST_DIR}/markov_head/sources.cmake")
