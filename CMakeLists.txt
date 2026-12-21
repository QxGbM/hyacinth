cmake_minimum_required (VERSION 3.18)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
option(USE_NCCL "Enable NCCL backend" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project("hyacin" LANGUAGES CXX)
unset(ENV{CUDAHOSTCXX})
set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90a;100a;103a;120a;121a")
  message(STATUS "CMAKE_CUDA_ARCHITECTURES not specified; defaulting to ${CMAKE_CUDA_ARCHITECTURES}")
endif()
enable_language(CUDA)
if(NOT CMAKE_CUDA_HOST_COMPILER STREQUAL CMAKE_CXX_COMPILER)
  message(FATAL_ERROR "The C++ and CUDA host compilers must match. Configure a fresh build directory with CMAKE_CXX_COMPILER.")
endif()

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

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

set(cxx_warning_options)
if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
  set(cxx_warning_options -Minform=warn -Werror -Wfatal-errors)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
  set(cxx_warning_options -Wall -Wextra -Werror -Wfatal-errors)
endif()
set(cuda_warning_options -Werror=all-warnings)
if(cxx_warning_options)
  list(JOIN cxx_warning_options "," cuda_host_warning_options)
  list(APPEND cuda_warning_options "-Xcompiler=${cuda_host_warning_options}")
endif()
set_source_files_properties(${CPP_SOURCES} PROPERTIES COMPILE_OPTIONS "${cxx_warning_options}")
set_source_files_properties(${CU_SOURCES} PROPERTIES COMPILE_OPTIONS "${cuda_warning_options}")

add_library(hyacin SHARED ${CPP_SOURCES} ${CU_SOURCES})
target_include_directories(hyacin PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_PREFIX}/include>)
target_link_libraries(hyacin PUBLIC CUDA::cudart CUDA::cublas CUDA::cusolver)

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

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(CTest)
  if(BUILD_TESTING)
    add_subdirectory(tests)
  endif()
endif()
