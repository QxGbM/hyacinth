enable_language(C)

add_executable(check_workspace check_workspace.cpp)
hyacin_enable_warnings(check_workspace)
target_include_directories(check_workspace PRIVATE ../src)
target_link_libraries(check_workspace PRIVATE Hyacin::IntBLAS intblas_cute)
add_test(NAME intblas.workspace COMMAND check_workspace)

add_executable(check_api check_api.c)
target_link_libraries(check_api PRIVATE Hyacin::IntBLAS)
add_test(NAME intblas.c_api COMMAND check_api)

add_executable(check_f16i32_gemm check_f16i32_gemm.cu)
intblas_cuda_target(check_f16i32_gemm)
target_link_libraries(check_f16i32_gemm PRIVATE Hyacin::IntBLAS)
add_test(NAME intblas.f16i32_gemm COMMAND check_f16i32_gemm)

# Also check 128-wide CuTe with 16 stages split unevenly three ways.
add_test(NAME intblas.syrk_remainder COMMAND bench_syrk 1024 640 3 1 128 3)
add_test(NAME intblas.syrk_batched COMMAND bench_syrk 65536 2048 4 1)

# Odd batch count and 130944/64 stages split unevenly seven ways.
add_test(NAME intblas.syrk_split COMMAND bench_syrk 130944 128 3 2 64 7)

set_tests_properties(intblas.syrk_split intblas.workspace intblas.c_api intblas.f16i32_gemm intblas.syrk_remainder intblas.syrk_batched
  PROPERTIES RESOURCE_LOCK intblas_gpu)
