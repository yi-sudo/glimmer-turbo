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
