if(TARGET ninfer_ops_moe)
  ninfer_add_ops_test(test_eplb_calibrator moe/test_eplb_calibrator.cu
    LIBS ninfer_eplb ninfer_ops_moe ninfer_ops_linear ninfer_ops_weight_preparer)
endif()
