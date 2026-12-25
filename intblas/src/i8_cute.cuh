#pragma once
#include "internal.hpp"
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_mma.hpp>

namespace hyacin::intblas {
template <class Input, class Output>
cublasStatus_t hopper_gemm(const Handle *h, dim3 grid, int tile, int k, Input a, int lda, int64_t sa,
                           Input b, int ldb, int64_t sb, Output c, int ldc, int64_t sc, int splits, int beta);

namespace {
using namespace cute;

// Four warps, K-major operands. Each thread moves 16 bytes per async copy.
using Mma = TiledMMA<MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
                     Layout<Shape<_2, _2, _1>>, Tile<_32, _32, _32>>;
using Load = decltype(make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, int8_t>{},
    Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _16>>{}));
using Shared = decltype(composition(Swizzle<2, 4, 3>{}, Layout<Shape<_16, _64>, Stride<_64, _1>>{}));
using LdMatrix = Copy_Atom<SM75_U32x4_LDSM_N, uint8_t>;

template <class Output>
__device__ int32_t *batch_output(Output c, int batch, int64_t stride) {
  if constexpr (std::is_same_v<Output, int32_t *>)
    return c + batch * stride;
  else
    return c[batch];
}

// Both layouts contain whole 64-by-4 rectangles. Leave padding and batch gaps untouched.
template <class Output>
__global__ void clear_output(Output c, int ldc, int64_t sc) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  batch_output(c, blockIdx.z, sc)[int64_t(col) * ldc + row] = 0;
}

// Common addressing and K partitioning for both MMA implementations.
template <int N, class Input, class Output>
__device__ auto gemm_tile(int k, Input a_batch, int lda, int64_t sa, Input b_batch, int ldb, int64_t sb,
                          Output c_batch, int ldc, int64_t sc, int splits) {
  int64_t row = blockIdx.y * N, col = blockIdx.x * N;
  // Balance whole MMA stages. The first remainder partitions get one
  // extra stage, so even non-divisible reductions need no masked loads.
  const int batch = blockIdx.z / splits, part = blockIdx.z % splits;
  const int stages = k / 64, base = stages / splits, extra = stages % splits;
  const int begin = part * base + (part < extra ? part : extra);
  const int count = base + int(part < extra);
  const int8_t *a, *b;
  int32_t *c = batch_output(c_batch, batch, sc);
  if constexpr (std::is_same_v<Output, int32_t *>) {
    a = a_batch + batch * sa;
    b = b_batch + batch * sb;
  } else {
    a = static_cast<const int8_t *>(a_batch[batch]);
    b = static_cast<const int8_t *>(b_batch[batch]);
  }
  a += begin * 64;
  b += begin * 64;
  c += row + col * ldc;
  auto input = make_layout(make_shape(Int<N>{}, _64{}, count), make_stride(int64_t(lda), _1{}, _64{}));
  auto left = make_tensor(make_gmem_ptr(a + row * lda), input);
  auto input_b = make_layout(make_shape(Int<N>{}, _64{}, count), make_stride(int64_t(ldb), _1{}, _64{}));
  auto right = make_tensor(make_gmem_ptr(b + col * ldb), input_b);
  auto output = make_tensor(make_gmem_ptr(c), make_shape(Int<N>{}, Int<N>{}), make_stride(_1{}, int64_t(ldc)));
  return make_tuple(left, right, output);
}

template <class Acc, class Dst>
__device__ void store_tile(Acc &acc, Dst &dst, int splits, int beta) {
  // With one split each CTA owns its full tile.
  if (splits == 1) {
    if (beta) {
#pragma unroll
      for (int i = 0; i < size(acc); ++i) acc(i) += dst(i);
    }
    copy(acc, dst);
  } else {
#pragma unroll
    for (int i = 0; i < size(acc); ++i) atomicAdd(&dst(i), acc(i));
  }
}

template <int N, class Input, class Output>
__global__ void int8_gemm_kernel(int k, Input a_batch, int lda, int64_t sa,
                                 Input b_batch, int ldb, int64_t sb,
                                 Output c_batch, int ldc, int64_t sc, int splits, int beta = 0) {
  using ShapeMNK = Shape<Int<N>, Int<N>, _64>;
  using Loop = cutlass::gemm::collective::CollectiveMma<
      cutlass::gemm::MainloopSm80CpAsync<3>, ShapeMNK,
      int8_t, Stride<int64_t, _1>, int8_t, Stride<int64_t, _1>, Mma,
      Load, Shared, LdMatrix, cute::identity, Load, Shared, LdMatrix, cute::identity>;
  __shared__ __align__(16) char smem[sizeof(typename Loop::SharedStorage)];
  auto [left, right, output] = gemm_tile<N>(k, a_batch, lda, sa, b_batch, ldb, sb, c_batch, ldc, sc, splits);
  const int count = size<2>(left);
  auto dst = Mma{}.get_slice(threadIdx.x).partition_C(output);
  auto acc = partition_fragment_C(Mma{}, take<0, 2>(ShapeMNK{}));
  clear(acc);
  Loop{}(acc, left, right, acc, make_coord_iterator(shape<2>(left)), count,
         make_tuple(N, N, 0), threadIdx.x, smem);
  store_tile(acc, dst, splits, beta);
}
} // namespace
} // namespace hyacin::intblas
