enable_language(C)

add_executable(check_workspace check_workspace.cpp)
hyacin_enable_warnings(check_workspace)
target_include_directories(check_workspace PRIVATE ../src)
target_link_libraries(check_workspace PRIVATE Hyacin::IntBLAS)
add_test(NAME intblas.workspace COMMAND check_workspace)

add_executable(check_api check_api.c)
target_link_libraries(check_api PRIVATE Hyacin::IntBLAS)
add_test(NAME intblas.c_api COMMAND check_api)

add_executable(check_f16i32_gemm check_f16i32_gemm.cu)
intblas_cuda_target(check_f16i32_gemm)
target_link_libraries(check_f16i32_gemm PRIVATE Hyacin::IntBLAS CUDA::cublas)
add_test(NAME intblas.f16i32_gemm COMMAND check_f16i32_gemm)

# Unequal outer groups exercise both GEMM calls and beta=1 reuse.
add_test(NAME intblas.syrk_remainder COMMAND bench_syrk 3328 768 3 1 128 256 5)
add_test(NAME intblas.syrk_batched COMMAND bench_syrk 65536 2048 4 1)
add_test(NAME intblas.syrk_split COMMAND bench_syrk 130816 256 3 2)

set_tests_properties(intblas.syrk_split intblas.workspace intblas.c_api intblas.f16i32_gemm intblas.syrk_remainder intblas.syrk_batched
  PROPERTIES RESOURCE_LOCK intblas_gpu)

add_executable(check_pointer_syrk check_pointer_syrk.cpp)
hyacin_enable_warnings(check_pointer_syrk)
target_include_directories(check_pointer_syrk PRIVATE ../src)
target_link_libraries(check_pointer_syrk PRIVATE Hyacin::IntBLAS CUDA::cublas)
add_test(NAME intblas.pointer_syrk COMMAND check_pointer_syrk)
set_tests_properties(intblas.pointer_syrk PROPERTIES RESOURCE_LOCK intblas_gpu)

add_executable(check_pointer_gemm check_pointer_gemm.cu)
hyacin_enable_warnings(check_pointer_gemm)
target_link_libraries(check_pointer_gemm PRIVATE Hyacin::IntBLAS)
add_test(NAME intblas.pointer_gemm COMMAND check_pointer_gemm)
set_tests_properties(intblas.pointer_gemm PROPERTIES RESOURCE_LOCK intblas_gpu)
