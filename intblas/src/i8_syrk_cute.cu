#include "i8_cute.cuh"

namespace hyacin::intblas {
cublasStatus_t split_syrk(const Handle *h, int n, int k, const int8_t *a, int lda, int64_t sa,
                          int32_t *c, int ldc, int64_t sc, int batches, int tile, int splits) {
  if (h->sm_version < 80 || (tile != 64 && tile != 128) ||
      n / tile > 65535 || splits < 1 || splits > k / 64 || batches > 65535 / splits)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (splits > 1) {
    dim3 grid(n / 128, n / 2 < 65535 ? n / 2 : 65535, batches);
    clear_output<<<grid, dim3(128, 2), 0, h->stream>>>(n, c, ldc, sc);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  dim3 grid(n / tile, n / tile, batches * splits);
  if (tile == 64)
    int8_gemm_kernel<64><<<grid, 128, 0, h->stream>>>(k, a, lda, sa, a, lda, sa, c, ldc, sc, splits);
  else
    int8_gemm_kernel<128><<<grid, 128, 0, h->stream>>>(k, a, lda, sa, a, lda, sa, c, ldc, sc, splits);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
} // namespace hyacin::intblas
