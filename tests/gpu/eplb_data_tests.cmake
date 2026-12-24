ninfer_add_gpu_test(test_eplb_transfer_channel
  SOURCES test_eplb_transfer_channel.cu
  LIBS ninfer_eplb ninfer_models_common ninfer_distributed
)
target_include_directories(test_eplb_transfer_channel PRIVATE "${PROJECT_SOURCE_DIR}/src")
