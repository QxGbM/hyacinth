#include "i8_cute.cuh"

namespace hyacin::intblas {
static cublasStatus_t gemm(const Handle *h, int m, int n, int k,
                           const int8_t *a, int lda, int64_t sa, const int8_t *b, int ldb, int64_t sb,
                           int32_t *c, int ldc, int64_t sc, int batches) {
  const int one = 1, zero = 0;
  if (batches == 1) {
    return cublasGemmEx(h->blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one,
        a, CUDA_R_8I, lda, b, CUDA_R_8I, ldb, &zero, c, CUDA_R_32I, ldc,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
  }
  return cublasGemmStridedBatchedEx(h->blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one,
      a, CUDA_R_8I, lda, sa, b, CUDA_R_8I, ldb, sb, &zero, c, CUDA_R_32I, ldc, sc,
      batches, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
}

static cublasStatus_t small_gemm(const Handle *h, int m, int n, int k, const int8_t *a, int lda, int64_t sa,
                                 const int8_t *b, int ldb, int64_t sb, int32_t *c, int ldc, int64_t sc,
                                 int batches, int splits) {
  if (splits > 1) {
    clear_output<<<dim3(m / 128, n / 2, batches), dim3(128, 2), 0, h->stream>>>(n, c, ldc, sc);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  dim3 grid(n / 64, m / 64, batches * splits);
  int8_gemm_kernel<64, false><<<grid, 128, 0, h->stream>>>(k, a, lda, sa, b, ldb, sb, c, ldc, sc, splits);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
} // namespace hyacin::intblas

extern "C" cublasStatus_t hyacin_intblas_i8_i32_gemm(
    const hyacin_intblas_handle_t *h, int m, int n, int k,
    const int8_t *a, int lda, int64_t sa, const int8_t *b, int ldb, int64_t sb,
    int32_t *c, int ldc, int64_t sc, int batches) {
  using namespace hyacin::intblas;
  auto status = validate(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  // Size in 128x128 output tiles across all batches. Restrict the
  // single 64x64 specialization to underfilled grids measured on SM120.
  const int64_t tiles = int64_t(m / 128) * (n / 128);
  if (h->sm_version >= 80 && k <= 130944 && tiles <= (k <= 8192 ? 4 : 2) / batches) {
    const int splits = k <= 2048 ? 1 : k < 8192 ? 4 : 16;
    return small_gemm(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches, splits);
  }
  return gemm(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches);
}
