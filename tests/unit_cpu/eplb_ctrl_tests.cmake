ninfer_add_unit_test(test_eplb_planner
  SOURCES test_eplb_planner.cpp
  LIBS ninfer_eplb_core)
ninfer_add_unit_test(test_eplb_runtime_lockstep
  SOURCES test_eplb_runtime_lockstep.cpp
  LIBS ninfer_eplb)
