#include "internal.hpp"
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
template <bool Upper, int TileN>
__global__ __launch_bounds__(threads, TileN == 64 ? 2 : 1)
void staged_gemm(const Half *a, const Half *b, int32_t *c, int ldc, int k,
                 int lda, int ldb, int64_t sa, int64_t sb, int64_t sc) {
  const int first_row = blockIdx.x * tileM, first_col = blockIdx.y * TileN;
  if constexpr (Upper) {
    if (first_row >= first_col + TileN) return;
  }
  a += blockIdx.z * sa + int64_t(first_row) * lda;
  b += blockIdx.z * sb + int64_t(first_col) * ldb;
  c += blockIdx.z * sc + first_row + int64_t(first_col) * ldc;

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
        c[r + int64_t(s) * ldc] = total[i][l][z];
      }
}

template <bool Upper, int TileN>
static inline cublasStatus_t launch_staged(const Handle *h, int m, int n, int k,
                                           const Half *a, int lda, int64_t sa, const Half *b, int ldb, int64_t sb,
                                           int32_t *c, int ldc, int64_t sc, int batches) {
  constexpr int bytes = 2 * (tileM + TileN) * convK * sizeof(Half);
  if constexpr (bytes > 48 * 1024) {
    if (cudaFuncSetAttribute(staged_gemm<Upper, TileN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes) != cudaSuccess)
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  staged_gemm<Upper, TileN><<<dim3(m / tileM, n / TileN, batches), threads, bytes, h->stream>>>(
      a, b, c, ldc, k, lda, ldb, sa, sb, sc);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

// One warp per 32x32 tile for partial CTAs and non-vector-aligned panels.
template <bool Upper>
__global__ void f16_i32_gemm_kernel(const Half *a, const Half *b, int32_t *d, int ldc, int k,
                                    int lda, int ldb, int64_t sa, int64_t sb, int64_t sc) {
  if constexpr (Upper) {
    if (blockIdx.x > blockIdx.y) return;
  }
  a += blockIdx.z * sa + int64_t(blockIdx.x) * 32 * lda;
  b += blockIdx.z * sb + int64_t(blockIdx.y) * 32 * ldb;
  d += blockIdx.z * sc + blockIdx.x * 32 + int64_t(blockIdx.y) * 32 * ldc;
  using namespace cute;
  auto mma = make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{});
  auto thr = mma.get_slice(threadIdx.x);
  auto c = make_tensor(make_gmem_ptr(d), make_shape(_32{}, _32{}),
                       make_stride(_1{}, ldc));
  auto out = thr.partition_C(c);
  auto total = make_tensor<int32_t>(shape(out));
  clear(total);
  for (int start = 0; start < k; start += convK) {
    auto partial = make_tensor<float>(shape(out));
    clear(partial);
#pragma unroll 1
    for (int j = 0; j < convK; j += 16) {
      auto shape_ab = make_shape(_32{}, _16{});
      auto A = make_tensor(make_gmem_ptr(a + start + j), make_layout(shape_ab, make_stride(lda, _1{})));
      auto B = make_tensor(make_gmem_ptr(b + start + j), make_layout(shape_ab, make_stride(ldb, _1{})));
      auto ra = thr.partition_fragment_A(A);
      auto rb = thr.partition_fragment_B(B);
      copy(thr.partition_A(A), ra);
      copy(thr.partition_B(B), rb);
      cute::gemm(mma, ra, rb, partial);
    }
#pragma unroll
    for (int i = 0; i < size(total); ++i)
      total(i) += __float2int_rz(partial(i));
  }
  copy(total, out);
}

template <bool Upper>
static cublasStatus_t launch(const Handle *h, int m, int n, int k,
                             const void *a, int lda, int64_t sa, const void *b, int ldb, int64_t sb,
                             int32_t *c, int ldc, int64_t sc, int batches) {
  auto status = validate(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  if (h->sm_version < 80 || m % 32 || n % 32 || k % convK || n / 32 > 65535 || batches > 65535)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  auto aligned = [](const void *ptr, int ld, int64_t stride) {
    return reinterpret_cast<uintptr_t>(ptr) % sizeof(Vec) == 0 &&
           ld % halves_per_vec == 0 && stride % halves_per_vec == 0;
  };
  if (m % tileM == 0 && n % 64 == 0 && aligned(a, lda, sa) && aligned(b, ldb, sb)) {
    // A5000 crossover: prefer the larger tile for reuse on large products.
    auto dispatch = m > 4096 && n > 4096 && n % 128 == 0 ? launch_staged<Upper, 128> : launch_staged<Upper, 64>;
    return dispatch(h, m, n, k, static_cast<const Half *>(a), lda, sa, static_cast<const Half *>(b), ldb, sb,
                    c, ldc, sc, batches);
  }
  f16_i32_gemm_kernel<Upper><<<dim3(m / 32, n / 32, batches), 32, 0, h->stream>>>(
      static_cast<const Half *>(a), static_cast<const Half *>(b), c, ldc, k, lda, ldb, sa, sb, sc);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
} // namespace hyacin::intblas

extern "C" cublasStatus_t hyacin_intblas_f16_i32_gemm(
    const hyacin_intblas_handle_t *h, int m, int n, int k,
    const void *a, int lda, int64_t sa, const void *b, int ldb, int64_t sb,
    int32_t *c, int ldc, int64_t sc, int batches) {
  return hyacin::intblas::launch<false>(h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches);
}

extern "C" cublasStatus_t hyacin_intblas_f16_i32_upper_syrk(
    const hyacin_intblas_handle_t *h, int n, int k, const void *a, int lda, int64_t sa,
    int32_t *c, int ldc, int64_t sc, int batches) {
  return hyacin::intblas::launch<true>(h, n, n, k, a, lda, sa, a, lda, sa, c, ldc, sc, batches);
}
