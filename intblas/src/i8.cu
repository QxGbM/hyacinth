#include "internal.hpp"
#include "rankk.cuh"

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

template <class Op>
static cublasStatus_t rankk(const Handle *h, int n, int k, const int8_t *a, int lda, int64_t sa,
                            int32_t *c, int ldc, int64_t sc, int batches) {
  typename Op::Arguments args(GemmUniversalMode::kBatched, {n, n, k}, batches, {1, 0},
                              a, c, c, sa, sc, sc, lda, ldc, ldc);
  if (Op::can_implement(args) != cutlass::Status::kSuccess) return CUBLAS_STATUS_NOT_SUPPORTED;
  // CUTLASS 4.9's device wrapper reserves split-K semaphores whenever
  // batch_count > 1. Launch the underlying kernel directly: kBatched gives
  // each batch all of K and never fetches, waits on or releases a semaphore.
  using Kernel = typename Op::RankKkernel;
  using Tile = typename Op::ThreadblockShape;
  typename Op::ThreadblockSwizzle swizzle;
  auto tiles = swizzle.get_tiled_shape(args.problem_size, {Tile::kM, Tile::kN, Tile::kK}, batches);
  typename Kernel::Params params(args, tiles, k);
  constexpr int bytes = sizeof(typename Kernel::SharedStorage);
  if constexpr (bytes >= 48 * 1024) {
    if (cudaFuncSetAttribute(cutlass::Kernel<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes) != cudaSuccess)
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  cutlass::Kernel<Kernel><<<swizzle.get_grid_shape(tiles), Kernel::kThreadCount, bytes, h->stream>>>(params);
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
  return gemm(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches);
}

extern "C" cublasStatus_t hyacin_intblas_i8_i32_upper_syrk(
    const hyacin_intblas_handle_t *h, int n, int k, const int8_t *a, int lda, int64_t sa,
    int32_t *c, int ldc, int64_t sc, int batches) {
  using namespace hyacin::intblas;
  auto status = validate(h, n, n, k, a, lda, sa, a, lda, sa, c, ldc, sc, batches);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  // Initial A5000 heuristic. Keep the panel fallback for other architectures.
  if (h->sm_version == 86 && batches <= 65535 && n % 64 == 0 && k % 128 == 0 &&
      lda % 16 == 0 && sa % 16 == 0 && reinterpret_cast<uintptr_t>(a) % 16 == 0) {
    using Small = Rank<128, 64, 128, 64, 32>;
    using Square = Rank<128, 128, 64, 64, 64>;
    auto launch = batches == 1 ? rankk<Small> : rankk<Square>;
    status = launch(h, n, k, a, lda, sa, c, ldc, sc, batches);
    if (status != CUBLAS_STATUS_NOT_SUPPORTED) return status;
  }
  for (int j = 0; j < n;) {
    int width = (j == 0 && n % 512) ? n % 512 : 512;
    status = gemm(h, j + width, width, k, a, lda, sa, a + int64_t(j) * lda, lda, sa,
                  c + int64_t(j) * ldc, ldc, sc, batches);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    j += width;
  }
  return CUBLAS_STATUS_SUCCESS;
}
