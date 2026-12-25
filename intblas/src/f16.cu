#include "internal.hpp"
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/algorithm/gemm.hpp>

namespace hyacin::intblas {
using Half = cutlass::half_t;
// 64 * 512^2 = 2^24. Each integer partial is exact in FP32.
constexpr int convK = 64;

using Vec = cute::uint128_t;
constexpr int tileM = 128, threads = 256;
constexpr int halves_per_vec = sizeof(Vec) / sizeof(Half);
constexpr int vecs_per_row = convK / halves_per_vec;

// Swizzle the eight 16-byte vectors in each row so the eight rows of an
// LDSM matrix access distinct shared-memory banks.
static __device__ __forceinline__ int shared_index(int row, int vec) {
  return row * vecs_per_row + (vec ^ (row % vecs_per_row));
}

template <int Rows>
static __device__ __forceinline__ void stage_panel(Vec *dst, const Half *src, int ld) {
#pragma unroll
  for (int p = threadIdx.x; p < Rows * vecs_per_row; p += threads) {
    int row = p / vecs_per_row, vec = p % vecs_per_row;
    auto input = reinterpret_cast<const Vec *>(src + int64_t(row) * ld + vec * halves_per_vec);
    cute::SM80_CP_ASYNC_CACHEGLOBAL<Vec, Vec>::copy(*input, dst[shared_index(row, vec)]);
  }
}

// Eight warps per CTA. Each warp owns a 32x32 or 64x32 output tile.
// Budget registers for two resident CTAs with the 48 KiB rectangular tile.
template <int TileN, class Input, class Output>
__global__ __launch_bounds__(threads, TileN == 64 ? 2 : 1)
void staged_gemm(Input left, Input right, Output out, int ldc, int k,
                 int lda, int ldb, int64_t sa, int64_t sb, int64_t sc, int beta) {
  const int first_row = blockIdx.x * tileM, first_col = blockIdx.y * TileN;
  const Half *a, *b;
  int32_t *c;
  if constexpr (std::is_same_v<Output, int32_t *>) {
    a = left + blockIdx.z * sa;
    b = right + blockIdx.z * sb;
    c = out + blockIdx.z * sc;
  } else {
    a = static_cast<const Half *>(left[blockIdx.z]);
    b = static_cast<const Half *>(right[blockIdx.z]);
    c = out[blockIdx.z];
  }
  a += int64_t(first_row) * lda;
  b += int64_t(first_col) * ldb;
  c += first_row + int64_t(first_col) * ldc;

  constexpr int warpM = TileN / 2, fragments = warpM / 16;
  constexpr int stage_size = (tileM + TileN) * vecs_per_row;
  extern __shared__ __align__(16) unsigned char storage[];
  auto smem = reinterpret_cast<Vec *>(storage);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row = (warp % (tileM / warpM)) * warpM, col = (warp / (tileM / warpM)) * 32;
  auto load = [&](int start, int buffer) {
    Vec *base = smem + buffer * stage_size;
    stage_panel<tileM>(base, a + start, lda);
    stage_panel<TileN>(base + tileM * vecs_per_row, b + start, ldb);
    cute::cp_async_fence();
  };

  int32_t total[fragments][4][4] = {};
  load(0, 0);
#pragma unroll 1
  for (int start = 0; start < k; start += convK) {
    const int buffer = (start / convK) & 1;
    // Make the current tile visible and finish all reads of the other
    // buffer before reusing it for the next asynchronous copy.
    cute::cp_async_wait<0>();
    __syncthreads();
    if (start + convK < k) load(start + convK, 1 - buffer);
    const Vec *as = smem + buffer * stage_size;
    const Vec *bs = as + tileM * vecs_per_row;
    float partial[fragments][4][4] = {};
#pragma unroll
    for (int j = 0; j < convK; j += 16) {
      uint32_t ra[fragments][4], rb[4][2];
#pragma unroll
      for (int i = 0; i < fragments; ++i) {
        int index = shared_index(row + i * 16 + lane % 16, j / halves_per_vec + lane / 16);
        cute::SM75_U32x4_LDSM_N::copy(as[index], ra[i][0], ra[i][1], ra[i][2], ra[i][3]);
      }
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        int index = shared_index(col + l * 8 + lane % 8, j / halves_per_vec + (lane / 8) % 2);
        cute::SM75_U32x2_LDSM_N::copy(bs[index], rb[l][0], rb[l][1]);
      }
#pragma unroll
      for (int i = 0; i < fragments; ++i) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          auto &p = partial[i][l];
          cute::SM80_16x8x16_F32F16F16F32_TN::fma(
              p[0], p[1], p[2], p[3], ra[i][0], ra[i][1], ra[i][2], ra[i][3],
              rb[l][0], rb[l][1], p[0], p[1], p[2], p[3]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < fragments; ++i)
#pragma unroll
      for (int l = 0; l < 4; ++l)
#pragma unroll
        for (int z = 0; z < 4; ++z)
          total[i][l][z] += __float2int_rz(partial[i][l][z]);
  }

  // Each lane owns two adjacent columns in each half of an m16n8 fragment.
#pragma unroll
  for (int i = 0; i < fragments; ++i)
#pragma unroll
    for (int l = 0; l < 4; ++l)
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        int r = row + 16 * i + lane / 4 + 8 * (z / 2);
        int s = col + 8 * l + 2 * (lane % 4) + z % 2;
        auto &dst = c[r + int64_t(s) * ldc];
        if constexpr (!std::is_same_v<Output, int32_t *>) {
          if (beta) total[i][l][z] += dst;
        }
        dst = total[i][l][z];
      }
}

template <int TileN, class Input, class Output>
static inline cublasStatus_t launch_staged(const Handle *h, int m, int n, int k,
                                           Input a, int lda, int64_t sa, Input b, int ldb, int64_t sb,
                                           Output c, int ldc, int64_t sc, int batches, int beta) {
  constexpr int bytes = 2 * (tileM + TileN) * convK * sizeof(Half);
  if constexpr (bytes > 48 * 1024) {
    if (cudaFuncSetAttribute(staged_gemm<TileN, Input, Output>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes) != cudaSuccess)
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  staged_gemm<TileN, Input, Output><<<dim3(m / tileM, n / TileN, batches), threads, bytes, h->stream>>>(
      a, b, c, ldc, k, lda, ldb, sa, sb, sc, beta);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

static cublasStatus_t launch(const Handle *h, int m, int n, int k,
                             const void *a, int lda, int64_t sa, const void *b, int ldb, int64_t sb,
                             int32_t *c, int ldc, int64_t sc, int batches) {
  auto status = validate(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  if (h->sm_version < 80 || batches > 65535) return CUBLAS_STATUS_NOT_SUPPORTED;
  // All valid layouts support staged loads. Preserve the A5000 crossover.
  const bool square = m > 4096 && n > 4096;
  if (n / (square ? 128 : 64) > 65535) return CUBLAS_STATUS_NOT_SUPPORTED;
  auto dispatch = square ? launch_staged<128, const Half *, int32_t *>
                         : launch_staged<64, const Half *, int32_t *>;
  return dispatch(h, m, n, k, static_cast<const Half *>(a), lda, sa, static_cast<const Half *>(b), ldb, sb,
                  c, ldc, sc, batches, 0);
}
} // namespace hyacin::intblas

extern "C" cublasStatus_t hyacin_intblas_f16_i32_gemm(
    const hyacin_intblas_handle_t *h, int m, int n, int k,
    const void *a, int lda, int64_t sa, const void *b, int ldb, int64_t sb,
    int32_t *c, int ldc, int64_t sc, int batches) {
  return hyacin::intblas::launch(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches);
}

extern "C" cublasStatus_t hyacin_intblas_f16_i32_gemm_batched(
    const hyacin_intblas_handle_t *h, int m, int n, int k,
    const void *const *a, int lda, const void *const *b, int ldb,
    int beta, int32_t *const *c, int ldc, int batches) {
  using namespace hyacin::intblas;
  auto status = validate_batched(h, m, n, k, a, lda, b, ldb, beta, c, ldc, batches);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  if (h->sm_version < 80 || m % 128 || n / 64 > 65535 || batches > 65535)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  return launch_staged<64>(h, m, n, k, a, lda, 0, b, ldb, 0, c, ldc, 0, batches, beta);
}
