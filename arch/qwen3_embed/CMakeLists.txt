if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(qwen3_embed LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(qwen3_embed architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_embed.cpp)
