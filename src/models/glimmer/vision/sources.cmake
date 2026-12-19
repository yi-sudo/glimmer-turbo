# Muse Glimmer vision component. Self-contained: depends on models/common only.
# config.cpp and image.cpp are needed at load time (config parsing, processor_config.json).
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/binding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/image.cpp")
target_sources(ninfer_model_control PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/geometry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/control.cpp")
target_sources(ninfer_model_execution PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution.cpp")
