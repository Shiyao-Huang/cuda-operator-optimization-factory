cmake_minimum_required(VERSION 3.22)

project(cudaCase VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
if(CUDAToolkit_VERSION VERSION_LESS 12.0)
  message(FATAL_ERROR "cudaCase requires CUDA Toolkit >= 12.0")
endif()

set(CUDA_CASE_CUDA_ARCHITECTURES "80;90" CACHE STRING "CUDA SM architectures to compile for")
set(CMAKE_CUDA_ARCHITECTURES "${CUDA_CASE_CUDA_ARCHITECTURES}")

option(CUDA_CASE_ENABLE_WARNINGS "Enable host compiler warnings" ON)
option(CUDA_CASE_ENABLE_LINEINFO "Emit CUDA lineinfo for profiling" ON)
option(CUDA_CASE_ENABLE_PTXAS_INFO "Emit PTXAS verbose info" ON)
option(CUDA_CASE_BUILD_TESTS "Build CUDA smoke tests" ON)
option(CUDA_CASE_BUILD_BENCHMARKS "Build CUDA benchmark samples" ON)

function(cuda_case_apply_defaults target)
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)

  if(CUDA_CASE_ENABLE_WARNINGS)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
  endif()

  set(cuda_compile_options --extended-lambda --expt-relaxed-constexpr)
  if(CUDA_CASE_ENABLE_LINEINFO)
    list(APPEND cuda_compile_options -lineinfo)
  endif()
  if(CUDA_CASE_ENABLE_PTXAS_INFO)
    list(APPEND cuda_compile_options -Xptxas=-v)
  endif()

  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${cuda_compile_options}>)
  set_target_properties(${target} PROPERTIES
    CUDA_ARCHITECTURES "${CUDA_CASE_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RUNTIME_LIBRARY Shared
  )
  target_link_libraries(${target} PRIVATE CUDA::cudart)
endfunction()

add_subdirectory(src)

if(CUDA_CASE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(CUDA_CASE_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
