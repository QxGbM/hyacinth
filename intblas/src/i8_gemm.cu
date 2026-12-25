#include "i8_cute.cuh"
#include "i8_plan.hpp"
#include "lt_gemm.hpp"

namespace hyacin::intblas {
template <class Input, class Output>
static cublasStatus_t small_gemm(const Handle *h, int m, int n, int k, Input a, int lda, int64_t sa,
                                 Input b, int ldb, int64_t sb, Output c, int ldc, int64_t sc,
                                 int batches, SmallGemmPlan plan, int beta) {
  const auto [tile, splits] = plan;
  // A second SYRK group (beta=1) accumulates directly into the first group's tiles.
  if (splits > 1 && !beta) {
    clear_output<<<dim3(m / 64, n / 4, batches), dim3(64, 4), 0, h->stream>>>(c, ldc, sc);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  dim3 grid(n / tile, m / tile, batches * splits);
#ifdef HYACIN_INTBLAS_SM90A
  if (h->sm_version == 90)
    return hopper_gemm(h, grid, tile, k, a, lda, sa, b, ldb, sb, c, ldc, sc, splits, beta);
#endif
  if (tile == 128)
    int8_gemm_kernel<128><<<grid, 128, 0, h->stream>>>(k, a, lda, sa, b, ldb, sb, c, ldc, sc, splits, beta);
  else
    int8_gemm_kernel<64><<<grid, 128, 0, h->stream>>>(k, a, lda, sa, b, ldb, sb, c, ldc, sc, splits, beta);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
} // namespace hyacin::intblas

extern "C" cublasStatus_t hyacin_intblas_i8_i32_gemm(
    const hyacin_intblas_handle_t *h, int m, int n, int k,
    const int8_t *a, int lda, int64_t sa, const int8_t *b, int ldb, int64_t sb,
    int32_t *c, int ldc, int64_t sc, int batches, int split_k) {
  using namespace hyacin::intblas;
  auto status = validate(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  SmallGemmPlan plan;
  status = gemm_plan(*h, m, n, k, batches, split_k, plan);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  if (plan.splits)
    return small_gemm(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches, plan, 0);
  LtGemm lt;
  status = lt.select(h, m, n, k, lda, ldb, ldc, batches, CUBLASLT_BATCH_MODE_STRIDED, 128, sa, sb, sc);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  return lt.submit(h, a, b, c, 0);
}

extern "C" cublasStatus_t hyacin_intblas_i8_i32_gemm_batched(
    const hyacin_intblas_handle_t *h, int m, int n, int k,
    const void *const *a, int lda, const void *const *b, int ldb,
    int beta, int32_t *const *c, int ldc, int batches, int split_k) {
  using namespace hyacin::intblas;
  auto status = validate_batched(h, m, n, k, a, lda, b, ldb, beta, c, ldc, batches);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  SmallGemmPlan plan;
  status = gemm_plan(*h, m, n, k, batches, split_k, plan);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  if (plan.splits)
    return small_gemm(h, m, n, k, a, lda, 0, b, ldb, 0, c, ldc, 0, batches, plan, beta);
  LtGemm lt;
  status = lt.select(h, m, n, k, lda, ldb, ldc, batches, CUBLASLT_BATCH_MODE_POINTER_ARRAY, 16);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  // Lt writes through the device pointers and leaves the pointer array intact.
  return lt.submit(h, a, b, const_cast<int32_t **>(c), beta);
}
