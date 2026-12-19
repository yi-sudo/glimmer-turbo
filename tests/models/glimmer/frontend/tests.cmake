ninfer_add_test(ninfer_glimmer_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  LIBRARIES ninfer_model_control ninfer_jinja ninfer_grammar ninfer::json
  NEEDS_SOURCE_DIR)
# The real tokenizer and chat template come from GLIMMER_MODEL_DIR (default
# ~/models/Muse-Glimmer-1.5-30B-NVFP4); the test skips (77) when they are absent.
set_tests_properties(ninfer_glimmer_frontend_test PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES="
  SKIP_RETURN_CODE 77)
