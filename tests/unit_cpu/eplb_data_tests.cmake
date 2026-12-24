ninfer_add_unit_test(test_parallel_weight_eplb_slots
  SOURCES test_parallel_weight_eplb_slots.cpp
  PRIVATE_INCLUDES "${PROJECT_SOURCE_DIR}/src/models"
  LIBS ninfer_artifact ninfer_weight_meta ninfer_model_contract
)
