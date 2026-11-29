target_sources(ninfer_model_execution PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/session/planning.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/session/session.cpp"
)

target_sources(ninfer_model_control PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/work.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/control.cpp")
