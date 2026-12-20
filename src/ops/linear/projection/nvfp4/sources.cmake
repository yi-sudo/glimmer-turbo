target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n14336_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n16384_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n34816_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n5120_k17408.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/n4096_k6656.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/n256_k6656.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/n6656_k4096.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/n19968_k6656.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/n6656_k19968.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/n202112_k6656.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/n6656_k33280.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/n1024_k6656.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/decode_linear.cu"
)

target_sources(ninfer_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_a4_tma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/glimmer/a4_tma_prefill.cu"
)

if(NINFER_TARGET STREQUAL "dgx_spark")
  include("${CMAKE_CURRENT_LIST_DIR}/dgx_spark/sources.cmake")
endif()

if(NINFER_TARGET STREQUAL "rtx5090")
  include("${CMAKE_CURRENT_LIST_DIR}/rtx5090/sources.cmake")
endif()
