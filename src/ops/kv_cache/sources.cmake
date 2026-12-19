target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/append/kv_cache_append.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/append/dispatch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels/write.cu"
  "${CMAKE_CURRENT_LIST_DIR}/cyclic_d128/cyclic_kv_append.cu"
  "${CMAKE_CURRENT_LIST_DIR}/cyclic_d128/ragged_sliding_prefill.cu"
)

include("${CMAKE_CURRENT_LIST_DIR}/context_materialize/sources.cmake")
