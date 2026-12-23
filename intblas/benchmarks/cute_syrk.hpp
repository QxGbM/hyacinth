#pragma once
#include <cublas_v2.h>
#include <stdint.h>

namespace hyacin::intblas::benchmark {
cublasStatus_t cute_syrk(cudaStream_t stream, int n, int k, const int8_t *a, int lda, int64_t sa,
                         int32_t *c, int ldc, int64_t sc, int batches);
} // namespace hyacin::intblas::benchmark
