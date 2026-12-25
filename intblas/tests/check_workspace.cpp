#include "pointer_syrk.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)
#define CUDA(call) CHECK((call) == cudaSuccess)
#define BLAS(call) CHECK((call) == CUBLAS_STATUS_SUCCESS)

static void check_int8_plan() {
  using namespace hyacin::intblas;
  hyacin_intblas_handle_t h{};
  h.sm_count = 64;
  SmallGemmPlan plan;
  // Hold the SM count fixed to isolate architecture-dependent behavior.
  for (int version : {80, 86, 89, 90, 100, 103, 120, 121}) {
    h.sm_version = version;
    BLAS(gemm_plan(h, 128, 128, 4096, 1, 0, plan));
    CHECK(plan.tile == 64 && plan.splits > 1);
    BLAS(gemm_plan(h, 384, 384, 32768, 1, 0, plan));
    CHECK(plan.tile == 128 && plan.splits > 1);
    BLAS(gemm_plan(h, 192, 128, 4096, 1, 0, plan));
    CHECK(plan.tile == 64 && plan.splits == 4);
  }
  BLAS(gemm_plan(h, 2048, 1024, 2176, 2, 0, plan));
  CHECK(plan.splits == 0);
  BLAS(gemm_plan(h, 2048, 1024, 2176, 2, 5, plan));
  CHECK(plan.tile == 128 && plan.splits == 5);
  BLAS(gemm_plan(h, 192, 128, 2176, 3, 1, plan));
  CHECK(plan.tile == 64 && plan.splits == 1);
  h.sm_version = 75;
  BLAS(gemm_plan(h, 128, 128, 4096, 1, 0, plan));
  CHECK(plan.splits == 0);
}

int main() {
  check_int8_plan();
  cudaStream_t stream;
  cublasHandle_t blas;
  hyacin_intblas_handle_t h{};
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  BLAS(cublasCreate(&blas));
  BLAS(cublasSetStream(blas, stream));

  cudaMemPoolProps props{};
  props.allocType = cudaMemAllocationTypePinned;
  props.location.type = cudaMemLocationTypeDevice;
  CUDA(cudaGetDevice(&props.location.id));
  cudaMemPool_t pool;
  CUDA(cudaMemPoolCreate(&pool, &props));
  BLAS(hyacin_intblas_init(&h, blas, pool));
  CHECK(h.mempool == pool);
  constexpr int n = 1024, k = 3328, batches = 4, sa = k * n, sc = n * n;
  int8_t *a;
  int32_t *c;
  CUDA(cudaMalloc(&a, sa * batches));
  CUDA(cudaMalloc(&c, sc * batches * sizeof(*c)));
  CUDA(cudaMemsetAsync(a, 1, sa * batches, stream));

  // A private pool isolates the pointer arrays and B1 slots from cuBLAS.
  // After stream completion both direct and split calls must return all bytes.
  auto measure = [&](int parts) {
    uint64_t peak = 0, live = 0;
    CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &peak));
    if (parts)
      BLAS(hyacin::intblas::pointer_syrk(&h, n, k, a, k, sa, c, n, sc, batches, 128, 128, parts));
    else
      BLAS(hyacin_intblas_i8_i32_upper_syrk(&h, n, k, a, k, sa, c, n, sc, batches));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &live));
    CUDA(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &peak));
    CHECK(live == 0 && peak > 0);
    return peak;
  };
  measure(0);
  constexpr uint64_t slice = 36ULL * batches * 128 * 128 * sizeof(*c);
  CHECK(measure(1) < slice);
  // 3328 = 3 * 768 + 2 * 512. B2 reuses the first two output slots.
  const auto split = measure(5);
  CHECK(split >= 3 * slice && split < 4 * slice);
  // Rebinding the handle must redirect all later allocations. The original
  // pool stays alive and untouched until its owner destroys it.
  cudaMemPool_t first = pool;
  uint64_t peak = 0;
  CUDA(cudaMemPoolSetAttribute(first, cudaMemPoolAttrUsedMemHigh, &peak));
  CUDA(cudaMemPoolCreate(&pool, &props));
  BLAS(hyacin_intblas_init(&h, blas, pool));
  measure(0);
  CUDA(cudaMemPoolGetAttribute(first, cudaMemPoolAttrUsedMemHigh, &peak));
  CHECK(peak == 0);
  CUDA(cudaMemPoolDestroy(first));
  CUDA(cudaFree(c));
  CUDA(cudaFree(a));
  CUDA(cudaMemPoolDestroy(pool));
  BLAS(cublasDestroy(blas));
  CUDA(cudaStreamDestroy(stream));
}
