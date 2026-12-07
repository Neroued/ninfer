add_subdirectory(unit_cpu)
if(NINFER_HAS_GPU)
  add_subdirectory(gpu)
endif()
