#pragma once
#include "internal.hpp"
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_mma.hpp>

namespace hyacin::intblas {
namespace {
using namespace cute;

// Four warps, K-major operands. Each thread moves 16 bytes per async copy.
// Upper SYRK supplies the same input for both operands.
using Mma = TiledMMA<MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
                     Layout<Shape<_2, _2, _1>>, Tile<_32, _32, _32>>;
using Load = decltype(make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, int8_t>{},
    Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _16>>{}));
using Shared = decltype(composition(Swizzle<2, 4, 3>{}, Layout<Shape<_16, _64>, Stride<_64, _1>>{}));
using LdMatrix = Copy_Atom<SM75_U32x4_LDSM_N, uint8_t>;

// Clear only the active output rectangle, preserving padding and gaps between batches.
// A separate grid establishes stream ordering before the atomic updates.
__global__ void clear_output(int n, int32_t *c, int ldc, int64_t sc) {
  int row = blockIdx.x * 128 + threadIdx.x;
  for (int col = blockIdx.y * 2 + threadIdx.y; col < n; col += gridDim.y * 2)
    c[blockIdx.z * sc + int64_t(col) * ldc + row] = 0;
}

template <int N, bool Upper = true>
__global__ void int8_gemm_kernel(int k, const int8_t *a, int lda, int64_t sa,
                                 const int8_t *b, int ldb, int64_t sb,
                                 int32_t *c, int ldc, int64_t sc, int splits) {
  if (Upper && blockIdx.y > blockIdx.x) return;
  using ShapeMNK = Shape<Int<N>, Int<N>, _64>;
  using Loop = cutlass::gemm::collective::CollectiveMma<
      cutlass::gemm::MainloopSm80CpAsync<3>, ShapeMNK,
      int8_t, Stride<int64_t, _1>, int8_t, Stride<int64_t, _1>, Mma,
      Load, Shared, LdMatrix, cute::identity, Load, Shared, LdMatrix, cute::identity>;
  __shared__ __align__(16) char smem[sizeof(typename Loop::SharedStorage)];
  int64_t row = blockIdx.y * N, col = blockIdx.x * N;
  // Balance whole MMA stages. The first remainder partitions get one
  // extra stage, so even non-divisible reductions need no masked loads.
  const int batch = blockIdx.z / splits, part = blockIdx.z % splits;
  const int stages = k / 64, base = stages / splits, extra = stages % splits;
  const int begin = part * base + (part < extra ? part : extra);
  const int count = base + int(part < extra);
  a += batch * sa + begin * 64;
  b += batch * sb + begin * 64;
  c += batch * sc + row + col * ldc;
  auto input = make_layout(make_shape(Int<N>{}, _64{}, count), make_stride(int64_t(lda), _1{}, _64{}));
  auto left = make_tensor(make_gmem_ptr(a + row * lda), input);
  auto input_b = make_layout(make_shape(Int<N>{}, _64{}, count), make_stride(int64_t(ldb), _1{}, _64{}));
  auto right = make_tensor(make_gmem_ptr(b + col * ldb), input_b);
  auto output = make_tensor(make_gmem_ptr(c), make_shape(Int<N>{}, Int<N>{}), make_stride(_1{}, int64_t(ldc)));
  auto dst = Mma{}.get_slice(threadIdx.x).partition_C(output);
  auto acc = partition_fragment_C(Mma{}, take<0, 2>(ShapeMNK{}));
  clear(acc);
  Loop{}(acc, left, right, acc, make_coord_iterator(shape<2>(left)), count,
         make_tuple(N, N, 0), threadIdx.x, smem);
  // Each active CTA owns its full tile, including diagonal tiles.
  if (splits == 1) {
    copy(acc, dst);
  } else {
#pragma unroll
    for (int i = 0; i < size(acc); ++i) atomicAdd(&dst(i), acc(i));
  }
}
} // namespace
} // namespace hyacin::intblas
