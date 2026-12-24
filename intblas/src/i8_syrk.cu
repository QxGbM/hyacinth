#include "internal.hpp"
#include "full_rank.cuh"
#include "syrk_plan.hpp"

namespace hyacin::intblas {
static cublasStatus_t rankk(const Handle *h, int n, int k, const int8_t *a, int lda, int64_t sa,
                            int32_t *c, int ldc, int64_t sc, int batches) {
  using Op = Rank<128, 128, 64, 64, 64>;
  using Kernel = FullTileRankK<Op::RankKkernel>;
  Kernel::Arguments args(GemmUniversalMode::kBatched, {n, n, k}, batches, {1, 0},
                              a, c, c, sa, sc, sc, lda, ldc, ldc);
  if (Kernel::can_implement(args) != cutlass::Status::kSuccess) return CUBLAS_STATUS_NOT_SUPPORTED;
  // CUTLASS 4.9's device wrapper reserves split-K semaphores whenever
  // batch_count > 1. Launch the underlying kernel directly: kBatched gives
  // each batch all of K and never fetches, waits on or releases a semaphore.
  using Tile = Op::ThreadblockShape;
  Op::ThreadblockSwizzle swizzle;
  auto tiles = swizzle.get_tiled_shape(args.problem_size, {Tile::kM, Tile::kN, Tile::kK}, batches);
  Kernel::Params params(args, tiles, k);
  constexpr int bytes = sizeof(Kernel::SharedStorage);
  if constexpr (bytes >= 48 * 1024) {
    if (cudaFuncSetAttribute(cutlass::Kernel<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes) != cudaSuccess)
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  cutlass::Kernel<Kernel><<<swizzle.get_grid_shape(tiles), Kernel::kThreadCount, bytes, h->stream>>>(params);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
} // namespace hyacin::intblas

extern "C" cublasStatus_t hyacin_intblas_i8_i32_upper_syrk(
    const hyacin_intblas_handle_t *h, int n, int k, const int8_t *a, int lda, int64_t sa,
    int32_t *c, int ldc, int64_t sc, int batches) {
  using namespace hyacin::intblas;
  auto status = validate(h, n, n, k, a, lda, sa, a, lda, sa, c, ldc, sc, batches);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  // Bound grid.y for the narrowest tile and grid.z for kBatched.
  if (h->sm_version < 80 || n / 64 > 65535 || batches > 65535)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  const auto plan = syrk_plan(n, k, batches, h->sm_count);
  if (plan.splits == 0)
    return rankk(h, n, k, a, lda, sa, c, ldc, sc, batches);
  return split_syrk(h, n, k, a, lda, sa, c, ldc, sc, batches, plan.tile, plan.splits);
}
