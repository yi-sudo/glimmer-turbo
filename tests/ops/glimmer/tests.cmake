# Glimmer 1.5 op-reuse smoke probes (not a product test set).
set(_g "${CMAKE_CURRENT_LIST_DIR}")
set(_l "${CMAKE_CURRENT_LIST_DIR}/../linear")
function(glimmer_linear target)
  add_executable(${target} ${ARGN})
  ninfer_test_includes(${target})
  ninfer_op_oracle_options(${target})
  target_link_libraries(${target} PRIVATE ninfer_linear_test_support)
endfunction()
glimmer_linear(glimmer_linear_projection ${_g}/glimmer_linear_projection.cpp
  ${_l}/projection/runner.cpp ${_l}/projection/output_scan.cu)
glimmer_linear(glimmer_linear_swiglu ${_g}/glimmer_linear_swiglu.cpp ${_l}/swiglu/runner.cpp)
glimmer_linear(glimmer_linear_split ${_g}/glimmer_linear_split.cpp ${_l}/split/runner.cpp)
glimmer_linear(glimmer_linear_add ${_g}/glimmer_linear_add.cpp ${_l}/add/runner.cpp)
add_executable(glimmer_ops ${_g}/glimmer_ops_main.cpp ${_g}/g_norm.cpp ${_g}/g_fused.cpp
  ${_g}/g_resadd.cpp ${_g}/g_sigmoid.cpp ${_g}/g_softcap.cpp ${_g}/g_rope.cpp ${_g}/g_sampling.cpp
  ${_g}/g_embed.cpp ${_g}/g_api.cpp ${_g}/g_swa.cpp ${_g}/g_selector.cpp ${_g}/g_silu.cpp)
ninfer_test_includes(glimmer_ops)
ninfer_op_oracle_options(glimmer_ops)
target_link_libraries(glimmer_ops PRIVATE ninfer_ops ninfer_op_test_support)
glimmer_linear(glimmer_linear_direct ${_g}/glimmer_linear_direct.cpp)
ninfer_add_op_test(glimmer_ctxkv SOURCES ${_g}/glimmer_ctxkv.cpp ${_g}/../kv_cache/context_kv_materialize_bf16.cpp LIBRARIES ninfer_ops)
ninfer_add_op_test(glimmer_global_attention SOURCES ${_g}/glimmer_global_attention.cpp LIBRARIES ninfer_ops)

# K3 (DFlash-2 drafter): numeric tests for the drafter geometries.
glimmer_linear(glimmer_drafter_linear_projection ${_g}/drafter_linear_projection.cpp
  ${_l}/projection/runner.cpp ${_l}/projection/output_scan.cu)
glimmer_linear(glimmer_drafter_linear_split ${_g}/drafter_linear_split.cpp ${_l}/split/runner.cpp)
glimmer_linear(glimmer_drafter_linear_swiglu ${_g}/drafter_linear_swiglu.cpp ${_l}/swiglu/runner.cpp)
add_executable(glimmer_drafter_linear_topk ${_g}/drafter_linear_topk.cpp)
ninfer_test_includes(glimmer_drafter_linear_topk)
ninfer_op_oracle_options(glimmer_drafter_linear_topk)
target_link_libraries(glimmer_drafter_linear_topk PRIVATE ninfer_ops ninfer_op_test_support)

# M2-batch: concurrency and ragged sliding prefill.
glimmer_linear(glimmer_linear_row_independence ${_g}/glimmer_linear_row_independence.cpp)
ninfer_add_op_test(glimmer_sliding_prefill SOURCES ${_g}/glimmer_sliding_prefill.cpp LIBRARIES ninfer_ops)

# K4: W4A16 split-K MMA routes at batched-decode / DFlash-2 verification token extents.
glimmer_linear(glimmer_linear_mid_tokens ${_g}/glimmer_linear_mid_tokens.cpp
  ${_l}/projection/runner.cpp ${_l}/projection/output_scan.cu)
glimmer_linear(glimmer_linear_row_independence_mid ${_g}/glimmer_linear_row_independence_mid.cpp)
# K5: W4A4 MLP routes (pipelined / split-K A4 MMA) at decode, verification and prefill extents.
glimmer_linear(glimmer_linear_mlp_a4 ${_g}/glimmer_linear_mlp_a4.cpp
  ${_l}/projection/runner.cpp ${_l}/projection/output_scan.cu)
glimmer_linear(glimmer_linear_row_independence_a4 ${_g}/glimmer_linear_row_independence_a4.cpp)
glimmer_linear(glimmer_drafter_linear_split_mid ${_g}/drafter_linear_split_mid.cpp ${_l}/split/runner.cpp)
glimmer_linear(glimmer_drafter_linear_swiglu_mid ${_g}/drafter_linear_swiglu_mid.cpp ${_l}/swiglu/runner.cpp)
add_executable(glimmer_drafter_linear_topk_mid ${_g}/drafter_linear_topk_mid.cpp)
ninfer_test_includes(glimmer_drafter_linear_topk_mid)
ninfer_op_oracle_options(glimmer_drafter_linear_topk_mid)
target_link_libraries(glimmer_drafter_linear_topk_mid PRIVATE ninfer_ops ninfer_op_test_support)
# K7: token-tile-sized W4A16 routes at DFlash-2 verification extents (q / gate, o, output head, top-k head).
glimmer_linear(glimmer_linear_verify_tokens ${_g}/glimmer_linear_verify_tokens.cpp
  ${_l}/projection/runner.cpp ${_l}/projection/output_scan.cu)
glimmer_linear(glimmer_linear_row_independence_verify ${_g}/glimmer_linear_row_independence_verify.cpp)
add_executable(glimmer_drafter_linear_topk_verify ${_g}/drafter_linear_topk_verify.cpp)
ninfer_test_includes(glimmer_drafter_linear_topk_verify)
ninfer_op_oracle_options(glimmer_drafter_linear_topk_verify)
target_link_libraries(glimmer_drafter_linear_topk_verify PRIVATE ninfer_ops ninfer_op_test_support)
glimmer_linear(glimmer_drafter_linear_swiglu_verify ${_g}/drafter_linear_swiglu_verify.cpp ${_l}/swiglu/runner.cpp)

# K10: bit-identity hash probe for the Glimmer A16 routes at 1..16 columns.
glimmer_linear(glimmer_k10_bitcmp ${_g}/k10_bitcmp.cpp)
glimmer_linear(glimmer_k10_fused ${_g}/glimmer_k10_fused.cpp)
