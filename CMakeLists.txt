cmake_minimum_required (VERSION 3.18)

project(hyacin LANGUAGES CXX)
option(USE_NCCL "Enable NCCL backend" ON)
include(intblas/cmake/HyacinCUDA.cmake)

set(CPP_SOURCES
  src/gram_id.cpp
  src/hyacin_herk.cpp
  src/lra.cpp
  src/utils.cpp
)

set(CU_SOURCES
  src/allreduce_1drow.cu
  src/crt_diag_real.cu
  src/crt_extra_imag.cu
  src/crt_extra_real.cu
  src/crt_reconstruct_complex.cu
  src/crt_reconstruct_real.cu
  src/crt_rotate.cu
  src/fp_exponent.cu
  src/fp_i63tp_dequantize.cu
  src/gram_evd.cu
  src/hyacin_potrfp.cu
  src/limbs_cross_imag.cu
  src/limbs_cross_real.cu
  src/limbs_diag.cu
  src/matcopy.cu
  src/matmul_fp16_complex.cu
  src/quantize_crt_complex.cu
  src/quantize_crt_real.cu
  src/quantize_limbs.cu
)

add_library(hyacin SHARED ${CPP_SOURCES} ${CU_SOURCES})
hyacin_enable_warnings(hyacin)
target_include_directories(hyacin
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>)
target_link_libraries(hyacin
  PRIVATE Hyacin::IntBLAS
  PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cusolver)
set_property(TARGET hyacin APPEND PROPERTY INSTALL_RPATH "$ORIGIN")

if(USE_NCCL)
  find_path(NCCL_INCLUDE_DIRS NAMES nccl.h HINTS ENV NCCL_PATH ENV CPATH ENV C_INCLUDE_PATH ENV CPLUS_INCLUDE_PATH PATH_SUFFIXES include)
  find_library(NCCL_LIBRARIES NAMES nccl HINTS ENV NCCL_PATH ENV LD_LIBRARY_PATH ENV LIBRARY_PATH PATH_SUFFIXES lib lib64)

  if (NCCL_INCLUDE_DIRS AND NCCL_LIBRARIES)
    message(STATUS "Found NCCL include: ${NCCL_INCLUDE_DIRS}")
    message(STATUS "Found NCCL library: ${NCCL_LIBRARIES}")
    target_include_directories(hyacin PUBLIC ${NCCL_INCLUDE_DIRS})
    target_link_libraries(hyacin PUBLIC ${NCCL_LIBRARIES})
  else()
    message(FATAL_ERROR "NCCL not found.")
  endif()
else()
  message(STATUS "NCCL: Disabled")
  target_compile_definitions(hyacin PUBLIC "HYACIN_BUILD_NO_NCCL")
endif()

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(CTest)
endif()
add_subdirectory(intblas)

message(STATUS "Will install to: ${CMAKE_INSTALL_PREFIX}")
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/hyacin.h DESTINATION include)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE" DESTINATION share/licenses/hyacin)
install(TARGETS hyacin EXPORT HyacinTargets LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(EXPORT HyacinTargets FILE HyacinTargets.cmake NAMESPACE Hyacin:: DESTINATION lib/cmake)
export(EXPORT HyacinTargets FILE HyacinTargets.cmake NAMESPACE Hyacin::)

include(CMakePackageConfigHelpers)
configure_package_config_file("${CMAKE_CURRENT_SOURCE_DIR}/HyacinConfig.cmake.in" "${CMAKE_CURRENT_BINARY_DIR}/HyacinConfig.cmake"
  INSTALL_DESTINATION lib/cmake)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/HyacinConfig.cmake DESTINATION lib/cmake)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND BUILD_TESTING)
  add_subdirectory(tests)
endif()
