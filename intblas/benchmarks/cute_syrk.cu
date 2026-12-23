#include "cute_syrk.hpp"
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_mma.hpp>

namespace hyacin::intblas::benchmark {
namespace {
using namespace cute;

// Four warps, K-major operands. Each thread moves 16 bytes per async copy.
// The same input supplies both sides of the MMA, at different row offsets.
using Mma = TiledMMA<MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>,
                     Layout<Shape<_2, _2, _1>>, Tile<_32, _32, _32>>;
using Load = decltype(make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, int8_t>{},
    Layout<Shape<_32, _4>, Stride<_4, _1>>{}, Layout<Shape<_1, _16>>{}));
using Shared = decltype(composition(Swizzle<2, 4, 3>{}, Layout<Shape<_16, _64>, Stride<_64, _1>>{}));
using LdMatrix = Copy_Atom<SM75_U32x4_LDSM_N, uint8_t>;

template <int N>
__global__ void gram(int k, const int8_t *a, int lda, int64_t sa, int32_t *c, int ldc, int64_t sc) {
  if (blockIdx.y > blockIdx.x) return;
  using ShapeMNK = Shape<Int<N>, Int<N>, _64>;
  using Loop = cutlass::gemm::collective::CollectiveMma<
      cutlass::gemm::MainloopSm80CpAsync<3>, ShapeMNK,
      int8_t, Stride<int64_t, _1>, int8_t, Stride<int64_t, _1>, Mma,
      Load, Shared, LdMatrix, cute::identity, Load, Shared, LdMatrix, cute::identity>;
  __shared__ __align__(16) char smem[sizeof(typename Loop::SharedStorage)];
  int64_t row = blockIdx.y * N, col = blockIdx.x * N;
  a += blockIdx.z * sa;
  c += blockIdx.z * sc + row + col * ldc;
  auto input = make_layout(make_shape(Int<N>{}, _64{}, k / 64), make_stride(int64_t(lda), _1{}, _64{}));
  auto left = make_tensor(make_gmem_ptr(a + row * lda), input);
  auto right = make_tensor(make_gmem_ptr(a + col * lda), input);
  auto output = make_tensor(make_gmem_ptr(c), make_shape(Int<N>{}, Int<N>{}), make_stride(_1{}, int64_t(ldc)));
  auto dst = Mma{}.get_slice(threadIdx.x).partition_C(output);
  auto acc = partition_fragment_C(Mma{}, take<0, 2>(ShapeMNK{}));
  clear(acc);
  Loop{}(acc, left, right, acc, make_coord_iterator(shape<2>(left)), k / 64,
         make_tuple(N, N, 0), threadIdx.x, smem);
  // Full diagonal tiles are permitted by the upper SYRK contract.
  copy(acc, dst);
}
} // namespace

cublasStatus_t cute_syrk(cudaStream_t stream, int n, int k, const int8_t *a, int lda, int64_t sa,
                         int32_t *c, int ldc, int64_t sc, int batches) {
  if (n % 64 || k % 64 || lda % 16 || sa % 16 || reinterpret_cast<uintptr_t>(a) % 16 ||
      batches > 65535 || n / 64 > 65535)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (n % 128 == 0)
    gram<128><<<dim3(n / 128, n / 128, batches), 128, 0, stream>>>(k, a, lda, sa, c, ldc, sc);
  else
    gram<64><<<dim3(n / 64, n / 64, batches), 128, 0, stream>>>(k, a, lda, sa, c, ldc, sc);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}
} // namespace hyacin::intblas::benchmark
