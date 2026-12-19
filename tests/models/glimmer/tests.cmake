ninfer_add_test(ninfer_glimmer_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_test(ninfer_glimmer_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES ninfer_model_loading)

# Test-only driver (not a registered test): raw token-id prompts through the public Engine.
add_executable(glimmer_run_tokens "${CMAKE_CURRENT_LIST_DIR}/glimmer_run_tokens.cpp")
ninfer_internal_includes(glimmer_run_tokens)
target_link_libraries(glimmer_run_tokens PRIVATE ninfer_engine ninfer_product_config)

ninfer_add_test(ninfer_glimmer_prefill_pacing_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_pacing.cpp"
  LIBRARIES ninfer_model_loading)
