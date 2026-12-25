cmake_minimum_required(VERSION 3.18)

project(hyacin-intblas LANGUAGES CXX)
if(NOT COMMAND hyacin_enable_warnings)
  include(cmake/HyacinCUDA.cmake)
endif()
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(CTest)
endif()

find_package(NvidiaCutlass CONFIG QUIET)
if(NOT TARGET nvidia::cutlass::cutlass)
  include(FetchContent)
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  message(STATUS "NvidiaCutlass package not found. Using CUTLASS headers via FetchContent")
  # Only the headers are needed. Skip CUTLASS's top-level project and install rules.
  FetchContent_Declare(cutlass
    URL https://github.com/NVIDIA/cutlass/archive/refs/tags/v4.9.0.tar.gz
    URL_HASH SHA256=9d64fe4f29d02b040ee43907b20710e2951c75a9e42c0353fff3428d160ed3a5
    SOURCE_SUBDIR include)
  FetchContent_MakeAvailable(cutlass)
  add_library(nvidia::cutlass::cutlass INTERFACE IMPORTED)
  target_include_directories(nvidia::cutlass::cutlass INTERFACE "${cutlass_SOURCE_DIR}/include")
endif()

function(intblas_cuda_target target)
  target_link_libraries(${target} PRIVATE nvidia::cutlass::cutlass)
  hyacin_enable_warnings(${target})
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>)
endfunction()

add_library(hyacin-intblas SHARED src/handle.cpp src/i8_gemm.cu src/f16.cu src/pointer_syrk.cu)
add_library(Hyacin::IntBLAS ALIAS hyacin-intblas)
intblas_cuda_target(hyacin-intblas)

# WGMMA requires an architecture-specific binary. Keep it out of generic
# PTX and leave builds without 90a on the portable CuTe implementation.
set(hopper_archs ${CMAKE_CUDA_ARCHITECTURES})
list(FILTER hopper_archs INCLUDE REGEX "^90a(-(real|virtual))?$")
if(hopper_archs)
  add_library(intblas_hopper OBJECT src/i8_hopper.cu)
  intblas_cuda_target(intblas_hopper)
  target_link_libraries(intblas_hopper PRIVATE CUDA::cublasLt CUDA::cudart)
  target_include_directories(intblas_hopper PRIVATE include)
  set_target_properties(intblas_hopper PROPERTIES CUDA_ARCHITECTURES "${hopper_archs}" POSITION_INDEPENDENT_CODE ON)
  target_sources(hyacin-intblas PRIVATE $<TARGET_OBJECTS:intblas_hopper>)
  target_compile_definitions(hyacin-intblas PRIVATE HYACIN_INTBLAS_SM90A)
endif()
set_target_properties(hyacin-intblas PROPERTIES EXPORT_NAME IntBLAS)
target_include_directories(hyacin-intblas
  PRIVATE src
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>)
target_link_libraries(hyacin-intblas PUBLIC CUDA::cublasLt CUDA::cudart)

add_executable(bench_syrk benchmarks/bench_syrk.cu)
hyacin_enable_warnings(bench_syrk)
target_include_directories(bench_syrk PRIVATE src)
target_link_libraries(bench_syrk PRIVATE Hyacin::IntBLAS CUDA::cublas)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

install(FILES include/hyacin_intblas.h DESTINATION include)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  install(TARGETS hyacin-intblas EXPORT IntBLASTargets LIBRARY DESTINATION lib)
  install(EXPORT IntBLASTargets NAMESPACE Hyacin:: DESTINATION lib/cmake/HyacinIntBLAS)
  install(FILES cmake/hyacinintblas-config.cmake DESTINATION lib/cmake/HyacinIntBLAS)
else()
  install(TARGETS hyacin-intblas EXPORT HyacinTargets LIBRARY DESTINATION lib)
endif()
