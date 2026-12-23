cmake_minimum_required(VERSION 3.18)

project(hyacin-intblas LANGUAGES CXX)
if(NOT COMMAND hyacin_enable_warnings)
  include(cmake/HyacinCUDA.cmake)
endif()
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(CTest)
endif()

find_package(NvidiaCutlass CONFIG REQUIRED)

function(intblas_cuda_target target)
  target_link_libraries(${target} PRIVATE nvidia::cutlass::cutlass)
  hyacin_enable_warnings(${target})
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>)
endfunction()

add_library(hyacin-intblas SHARED src/handle.cpp src/i8.cu src/f16.cu)
add_library(Hyacin::IntBLAS ALIAS hyacin-intblas)
intblas_cuda_target(hyacin-intblas)
set_target_properties(hyacin-intblas PROPERTIES EXPORT_NAME IntBLAS)
target_include_directories(hyacin-intblas
  PRIVATE src
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>)
target_link_libraries(hyacin-intblas PUBLIC CUDA::cublas CUDA::cudart)

# Keep the alternative INT8 CuTe kernel out of the public library.
add_library(bench_cute_syrk STATIC benchmarks/cute_syrk.cu)
intblas_cuda_target(bench_cute_syrk)
target_include_directories(bench_cute_syrk PUBLIC benchmarks)
target_link_libraries(bench_cute_syrk PRIVATE CUDA::cublas)

add_executable(bench_syrk benchmarks/bench_syrk.cu)
intblas_cuda_target(bench_syrk)
target_include_directories(bench_syrk PRIVATE src)
target_link_libraries(bench_syrk PRIVATE Hyacin::IntBLAS bench_cute_syrk)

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
