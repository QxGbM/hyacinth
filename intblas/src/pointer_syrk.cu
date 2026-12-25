#include "internal.hpp"
#include "pointer_syrk.hpp"
#include "lt_gemm.hpp"

namespace hyacin::intblas {
namespace {
template <class T>
__global__ void setup(PointerPlan p, int width, int jobs, const T *a, int lda, int64_t sa, int32_t *c,
                      int ldc, int64_t sc, const void **left, const void **right, int32_t **dst, int32_t **final,
                      int32_t *partial) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < int64_t(jobs) * (p.b1 + p.b2);
       i += gridDim.x * blockDim.x) {
    const int segment = i / jobs, job = i % jobs, panel = job / p.tiles;
    int row, col;
    tile_origin(p, width, job % p.tiles, row, col);
    const int offset = segment < p.b1 ? segment * p.k1 : p.b1 * p.k1 + (segment - p.b1) * p.k2;
    const T *base = a + panel * sa + offset;
    left[i] = base + int64_t(row) * lda;
    right[i] = base + int64_t(col) * lda;
    // B2 reuses the first B2 sets of output pointers with beta=1.
    if (segment < p.b1)
      dst[i] = partial ? partial + i * p.m * p.n : c + panel * sc + int64_t(col) * ldc + row;
    if (partial && !segment)
      final[job] = c + panel * sc + int64_t(col) * ldc + row;
  }
}

__global__ void reduce(PointerPlan p, int jobs, const int32_t *partial, int32_t *const *out, int ldc) {
  const int64_t slice = int64_t(jobs) * p.m * p.n;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < slice; i += gridDim.x * blockDim.x) {
    int sum = 0;
    for (int s = 0; s < p.b1; ++s)
      sum += partial[i + s * slice];
    const int job = i / (p.m * p.n), local = i % (p.m * p.n);
    out[job][int64_t(local / p.m) * ldc + local % p.m] = sum;
  }
}

int blocks(int64_t count) { return int(std::min<int64_t>((count + 255) / 256, 65535)); }
} // namespace

template <class T>
static cublasStatus_t run_syrk(const Handle *h, int width, int k, const T *a, int lda,
                            int64_t sa, int32_t *c, int ldc, int64_t sc, int panels, int tile_m, int tile_n,
                            int parts) {
  auto status = validate(h, width, width, k, a, lda, sa, a, lda, sa, c, ldc, sc, panels);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  if (!h->mempool)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (h->sm_version < 80)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  const auto plan = sizeof(T) == 1
      ? int8_pointer_plan(*h, width, k, panels, tile_m, tile_n, parts)
      : Int8PointerPlan{pointer_plan(width, k, panels, h->sm_count, tile_m, tile_n, parts)};
  const auto &p = plan.outer;
  if (!p.tiles || lda % 256 || ldc % 256 || sa % 256 || sc % 256)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  const int jobs = p.tiles * panels, count = jobs * (p.b1 + p.b2);
  if (sizeof(T) == 2 && (p.m % 128 || jobs * p.b1 > 65535))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  const int64_t slots = int64_t(jobs) * p.b1;
  const int64_t ptrs = 2LL * count + slots + (p.split() ? jobs : 0);
  const int64_t bytes = (ptrs * sizeof(void *) + 255) & ~int64_t(255);
  const int64_t elements = p.split() ? slots * p.m * p.n : 0;
  // The tail of the same stream-ordered allocation holds either outer
  // partials or the workspace requested by the selected Lt algorithm.
  size_t scratch = elements * sizeof(int32_t);
  LtGemm lt;
  if (plan.use_lt) {
    status = lt.select(h, p.m, p.n, k, lda, lda, ldc, jobs, CUBLASLT_BATCH_MODE_POINTER_ARRAY, 128);
    if (status != CUBLAS_STATUS_SUCCESS)
      return status;
    scratch = lt.choice.workspaceSize;
  }
  void *allocation = nullptr;
  if (cudaMallocFromPoolAsync(&allocation, bytes + scratch, h->mempool, h->stream) != cudaSuccess)
    return CUBLAS_STATUS_ALLOC_FAILED;
  const void **left = static_cast<const void **>(allocation), **right = left + count;
  int32_t **dst = static_cast<int32_t **>(allocation) + 2LL * count, **outputs = dst + slots;
  int32_t *partial = p.split() ? reinterpret_cast<int32_t *>(static_cast<char *>(allocation) + bytes) : nullptr;
  setup<<<blocks(count), 256, 0, h->stream>>>(p, width, jobs, a, lda, sa, c, ldc, sc, left, right, dst, outputs,
                                              partial);
  if (cudaGetLastError() != cudaSuccess)
    status = CUBLAS_STATUS_EXECUTION_FAILED;
  auto gemm = [&](int start, int length, int batches, int beta) {
    if (plan.use_lt)
      return lt.run(h, left, right, dst, 0, scratch ? static_cast<char *>(allocation) + bytes : nullptr);
    const int ld = p.split() ? p.m : ldc;
    if constexpr (sizeof(T) == 1)
      return hyacin_intblas_i8_i32_gemm_batched(h, p.m, p.n, length, left + start, lda, right + start,
                                                lda, beta, dst, ld, batches, plan.inner_splits);
    else
      return hyacin_intblas_f16_i32_gemm_batched(h, p.m, p.n, length, left + start, lda, right + start,
                                                 lda, beta, dst, ld, batches);
  };
  if (status == CUBLAS_STATUS_SUCCESS)
    status = gemm(0, p.k1, jobs * p.b1, 0);
  if (status == CUBLAS_STATUS_SUCCESS && p.b2)
    status = gemm(jobs * p.b1, p.k2, jobs * p.b2, 1);
  if (status == CUBLAS_STATUS_SUCCESS && p.split()) {
    reduce<<<blocks(int64_t(jobs) * p.m * p.n), 256, 0, h->stream>>>(p, jobs, partial, outputs, ldc);
    if (cudaGetLastError() != cudaSuccess)
      status = CUBLAS_STATUS_EXECUTION_FAILED;
  }
  if (cudaFreeAsync(allocation, h->stream) != cudaSuccess && status == CUBLAS_STATUS_SUCCESS)
    status = CUBLAS_STATUS_EXECUTION_FAILED;
  return status;
}

cublasStatus_t pointer_syrk(const Handle *h, int width, int k, const int8_t *a, int lda,
                            int64_t sa, int32_t *c, int ldc, int64_t sc, int panels, int tile_m, int tile_n,
                            int parts) {
  return run_syrk(h, width, k, a, lda, sa, c, ldc, sc, panels, tile_m, tile_n, parts);
}
} // namespace hyacin::intblas

extern "C" cublasStatus_t hyacin_intblas_i8_i32_upper_syrk(
    const hyacin_intblas_handle_t *h, int n, int k, const int8_t *a, int lda,
    int64_t sa, int32_t *c, int ldc, int64_t sc, int batches) {
  return hyacin::intblas::pointer_syrk(h, n, k, a, lda, sa, c, ldc, sc, batches);
}

extern "C" cublasStatus_t hyacin_intblas_f16_i32_upper_syrk(
    const hyacin_intblas_handle_t *h, int n, int k, const void *a, int lda,
    int64_t sa, int32_t *c, int ldc, int64_t sc, int batches) {
  return hyacin::intblas::run_syrk(h, n, k, static_cast<const uint16_t *>(a), lda, sa,
                                   c, ldc, sc, batches, 0, 0, 0);
}
