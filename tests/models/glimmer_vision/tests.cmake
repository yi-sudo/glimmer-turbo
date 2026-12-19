# Light library: the vision component plus the two models/common/vision sources it needs, so the
# GPU-free and op-level vision tests build without the whole model layer. (In the product build the
# same sources are listed by src/models/glimmer/vision/sources.cmake instead.)
set(GLIMMER_VISION_DIR "${PROJECT_SOURCE_DIR}/src/models/glimmer/vision")
add_library(ninfer_glimmer_vision_support STATIC
  "${GLIMMER_VISION_DIR}/config.cpp"
  "${GLIMMER_VISION_DIR}/image.cpp"
  "${GLIMMER_VISION_DIR}/geometry.cpp"
  "${GLIMMER_VISION_DIR}/control.cpp"
  "${GLIMMER_VISION_DIR}/execution.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/common/vision/window.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/common/vision/resources.cpp")
ninfer_internal_includes(ninfer_glimmer_vision_support)
target_link_libraries(ninfer_glimmer_vision_support PUBLIC ninfer_ops ninfer_runtime_support ninfer::json)

ninfer_add_test(ninfer_glimmer_vision_image_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image.cpp"
  LIBRARIES ninfer_glimmer_vision_support)
set_tests_properties(ninfer_glimmer_vision_image_test PROPERTIES
  ENVIRONMENT "CUDA_VISIBLE_DEVICES=" SKIP_RETURN_CODE 77)

# Needs CUDA, the real vision weights (reference-vision/pack) and the oracle outputs; SKIPs (77) otherwise.
add_executable(ninfer_glimmer_vision_acceptance_test "${CMAKE_CURRENT_LIST_DIR}/test_acceptance.cpp")
ninfer_test_includes(ninfer_glimmer_vision_acceptance_test)
target_link_libraries(ninfer_glimmer_vision_acceptance_test PRIVATE
  ninfer_glimmer_vision_support ninfer_op_test_support)
add_test(NAME ninfer_glimmer_vision_acceptance_test COMMAND ninfer_glimmer_vision_acceptance_test)
set_tests_properties(ninfer_glimmer_vision_acceptance_test PROPERTIES
  SKIP_RETURN_CODE 77 LABELS "gpu;real" TIMEOUT 600)
