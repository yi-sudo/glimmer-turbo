if(NINFER_TARGET STREQUAL "rtx5090")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/glimmer_vision_bf16.cu"
    "${CMAKE_CURRENT_LIST_DIR}/glimmer_vision_mxfp8_bias.cu"
    "${CMAKE_CURRENT_LIST_DIR}/glimmer_vision_nvfp4_mul_bias.cu"
  )
endif()
