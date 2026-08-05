cmake_minimum_required(VERSION 3.16)
project(rk3588_rknn_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RKNN_BUILD_RUNNER "Build the RKNN device runner (requires RKNN_SDK_ROOT)" OFF)

enable_testing()

add_executable(test_benchmark_stats tests/test_benchmark_stats.cpp)
target_include_directories(test_benchmark_stats PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME benchmark_stats COMMAND test_benchmark_stats)

if(RKNN_BUILD_RUNNER)
  if(NOT DEFINED RKNN_SDK_ROOT OR RKNN_SDK_ROOT STREQUAL "")
    message(FATAL_ERROR "RKNN_BUILD_RUNNER=ON requires -DRKNN_SDK_ROOT=/path/to/rknpu2")
  endif()
  if(NOT EXISTS "${RKNN_SDK_ROOT}/include/rknn_api.h")
    message(FATAL_ERROR "RKNN_SDK_ROOT does not contain include/rknn_api.h: ${RKNN_SDK_ROOT}")
  endif()

  add_executable(rknn_benchmark src/rknn_benchmark.cpp)
  target_include_directories(
    rknn_benchmark
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${RKNN_SDK_ROOT}/include
  )

  find_library(
    RKNN_RT_LIB
    NAMES rknnrt
    PATHS
      ${RKNN_SDK_ROOT}/lib
      ${RKNN_SDK_ROOT}/Linux/librknn_api/aarch64
      ${RKNN_SDK_ROOT}/runtime/Linux/librknn_api/aarch64
    NO_DEFAULT_PATH
  )
  if(NOT RKNN_RT_LIB)
    find_library(RKNN_RT_LIB NAMES rknnrt)
  endif()
  if(NOT RKNN_RT_LIB)
    message(FATAL_ERROR "Could not find librknnrt under RKNN_SDK_ROOT=${RKNN_SDK_ROOT}")
  endif()
  target_link_libraries(rknn_benchmark PRIVATE ${RKNN_RT_LIB})
  if(UNIX AND NOT APPLE)
    target_link_libraries(rknn_benchmark PRIVATE dl pthread m)
  endif()
endif()
