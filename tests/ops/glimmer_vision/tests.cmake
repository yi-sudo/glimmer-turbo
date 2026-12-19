# Glimmer 1.5 vision-encoder op smoke probe (not a product test set).
add_executable(glimmer_vision_ops "${CMAKE_CURRENT_LIST_DIR}/glimmer_vision_ops.cpp")
ninfer_test_includes(glimmer_vision_ops)
ninfer_op_oracle_options(glimmer_vision_ops)
target_link_libraries(glimmer_vision_ops PRIVATE ninfer_ops ninfer_linear_test_support ninfer_op_test_support)
