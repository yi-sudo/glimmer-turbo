# Muse Glimmer frontend sources. Include from src/models/CMakeLists.txt after both
# ninfer_model_loading and ninfer_model_control are defined:
#   include(glimmer/frontend/sources.cmake)
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/resources.cpp")

target_sources(ninfer_model_control PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/output.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/message_decoder.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/tool_grammar.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/media_expansion.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/processor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prefix_identity.cpp")
