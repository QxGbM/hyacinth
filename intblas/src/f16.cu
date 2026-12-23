#include "internal.hpp"
#include <cute/tensor.hpp>
#include <cute/algorithm/gemm.hpp>

namespace hyacin::intblas {
using Half = cutlass::half_t;
constexpr int segment = 256;

// One warp owns 32x32 outputs. Direct loads keep the arithmetic example small.
// Inputs are signed INT8 values represented exactly as FP16.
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
  for (int start = 0; start < k; start += segment) {
    auto partial = make_tensor<float>(shape(out));
    clear(partial);
#pragma unroll 1
    for (int j = 0; j < segment; j += 16) {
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
  if (h->sm_version < 80 || m % 32 || n % 32 || k % segment || n / 32 > 65535 || batches > 65535)
    return CUBLAS_STATUS_NOT_SUPPORTED;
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
