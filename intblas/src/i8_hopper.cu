#include "i8_cute.cuh"
#include <cutlass/arch/barrier.h>

namespace hyacin::intblas {
namespace {
// Hopper shared/shared WGMMA. Keep the 64-term K unit of the public split
// contract. Each pipeline slot holds an entire A and B tile.
constexpr int Stages = 6;
template <int N, class Input, class Output>
__global__ void hopper_kernel(int k, Input a_batch, int lda, int64_t sa, Input b_batch, int ldb, int64_t sb,
                              Output c_batch, int ldc, int64_t sc, int splits, int beta) {
  // Each warp group owns 64 rows and shares the B tile with its peers.
  constexpr int Groups = N / 64;
  using Op = std::conditional_t<N == 128, SM90_64x128x32_S32S8S8_SS_TN, SM90_64x64x32_S32S8S8_SS_TN>;
  auto mma = make_tiled_mma(Op{}, Layout<Shape<Int<Groups>, _1, _1>>{});
  auto load = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, int8_t>{},
                              Layout<Shape<Int<32 * Groups>, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _16>>{});
  auto tensors = gemm_tile<N>(k, a_batch, lda, sa, b_batch, ldb, sb, c_batch, ldc, sc, splits);
  const int count = size<2>(get<0>(tensors));
  extern __shared__ __align__(128) int8_t storage[];
  auto layout = tile_to_shape(GMMA::Layout_K_SW64_Atom<int8_t>{}, make_shape(Int<N>{}, _64{}, Int<Stages>{}));
  auto sA = make_tensor(make_smem_ptr(storage), layout);
  auto sB = make_tensor(make_smem_ptr(storage + N * 64 * Stages), layout);
  auto thread = load.get_slice(threadIdx.x);
  auto gA = thread.partition_S(get<0>(tensors));
  auto gB = thread.partition_S(get<1>(tensors));
  auto dA = thread.partition_D(as_position_independent_swizzle_tensor(sA));
  auto dB = thread.partition_D(as_position_independent_swizzle_tensor(sB));
  auto enqueue = [&](int i, int slot) {
    if (i < count) {
      copy(load, gA(_, _, _, i), dA(_, _, _, slot));
      copy(load, gB(_, _, _, i), dB(_, _, _, slot));
    }
    // Empty groups keep the same wait distance while draining short splits.
    cp_async_fence();
  };
#pragma unroll
  for (int i = 0; i < Stages - 1; ++i)
    enqueue(i, i);

  auto warp = mma.get_slice(threadIdx.x);
  auto fragA = warp.make_fragment_A(warp.partition_A(sA));
  auto fragB = warp.make_fragment_B(warp.partition_B(sB));
  auto dst = warp.partition_C(get<2>(tensors));
  auto acc = warp.make_fragment_C(dst);
  clear(acc);
  warpgroup_fence_operand(acc);
  int read = 0, write = Stages - 1;
#pragma unroll 1
  for (int i = 0; i < count; ++i) {
    cp_async_wait<Stages - 2>();
    // Publish completed cp.async writes to the WGMMA async proxy, then
    // wait for both warp groups to release the slot about to be reused.
    cutlass::arch::fence_view_async_shared();
    warpgroup_wait<0>();
    __syncthreads();
    enqueue(i + Stages - 1, write);
    warpgroup_arrive();
    cute::gemm(mma, fragA(_, _, _, read), fragB(_, _, _, read), acc);
    warpgroup_commit_batch();
    write = read;
    read = read + 1 == Stages ? 0 : read + 1;
  }
  warpgroup_wait<0>();
  warpgroup_fence_operand(acc);
  store_tile(acc, dst, splits, beta);
}

template <int N, class Input, class Output>
cublasStatus_t launch_hopper(const Handle *h, dim3 grid, int k, Input a, int lda, int64_t sa,
                             Input b, int ldb, int64_t sb, Output c, int ldc, int64_t sc, int splits, int beta) {
  constexpr int bytes = 2 * N * 64 * Stages;
  auto kernel = hopper_kernel<N, Input, Output>;
  if constexpr (bytes > 48 * 1024) {
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
      return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  constexpr int threads = 128 * (N / 64);
  kernel<<<grid, threads, bytes, h->stream>>>(k, a, lda, sa, b, ldb, sb, c, ldc, sc, splits, beta);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
} // namespace

template <class Input, class Output>
cublasStatus_t hopper_gemm(const Handle *h, dim3 grid, int tile, int k, Input a, int lda, int64_t sa,
                           Input b, int ldb, int64_t sb, Output c, int ldc, int64_t sc, int splits, int beta) {
  if (tile == 128)
    return launch_hopper<128>(h, grid, k, a, lda, sa, b, ldb, sb, c, ldc, sc, splits, beta);
  return launch_hopper<64>(h, grid, k, a, lda, sa, b, ldb, sb, c, ldc, sc, splits, beta);
}

template cublasStatus_t hopper_gemm(const Handle *, dim3, int, int, const int8_t *, int, int64_t,
                                    const int8_t *, int, int64_t, int32_t *, int, int64_t, int, int);
template cublasStatus_t hopper_gemm(const Handle *, dim3, int, int, const void *const *, int, int64_t,
                                    const void *const *, int, int64_t, int32_t *const *, int, int64_t, int, int);
} // namespace hyacin::intblas
