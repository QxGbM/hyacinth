#include "internal.hpp"
#include <cuda_runtime_api.h>

extern "C" cublasStatus_t hyacin_intblas_init(hyacin_intblas_handle_t *h, cublasHandle_t blas,
                                                cudaMemPool_t mempool) {
  if (!h || !blas || !mempool) return CUBLAS_STATUS_INVALID_VALUE;
  hyacin_intblas_handle_t tmp{};
  tmp.blas = blas;
  auto status = cublasGetStream(blas, &tmp.stream);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&tmp.device_id) != cudaSuccess ||
      cudaGetDeviceProperties(&prop, tmp.device_id) != cudaSuccess)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  cudaMemLocation device{};
  device.type = cudaMemLocationTypeDevice;
  device.id = tmp.device_id;
  cudaMemAccessFlags access{};
  if (cudaMemPoolGetAccess(&access, mempool, &device) != cudaSuccess ||
      access != cudaMemAccessFlagsProtReadWrite)
    return CUBLAS_STATUS_INVALID_VALUE;
  tmp.mempool = mempool;
  tmp.sm_count = prop.multiProcessorCount;
  tmp.sm_version = prop.major * 10 + prop.minor;
  *h = tmp;
  return CUBLAS_STATUS_SUCCESS;
}

namespace hyacin::intblas {
static cublasStatus_t validate_context(const Handle *h) {
  int device;
  if (cudaGetDevice(&device) != cudaSuccess || device != h->device_id)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  cudaStream_t stream;
  auto status = cublasGetStream(h->blas, &stream);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  cublasPointerMode_t mode;
  status = cublasGetPointerMode(h->blas, &mode);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  if (stream != h->stream || mode != CUBLAS_POINTER_MODE_HOST)
    return CUBLAS_STATUS_INVALID_VALUE;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t validate(const Handle *h, int m, int n, int k,
                        const void *a, int lda, int64_t sa, const void *b, int ldb, int64_t sb,
                        int32_t *c, int ldc, int64_t sc, int batches) {
  if (!h || !h->blas) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0 || batches <= 0 ||
      lda < k || ldb < k || ldc < m || sa < 0 || sb < 0 || sc < 0 ||
      (batches > 1 && sc < int64_t(n - 1) * ldc + m))
    return CUBLAS_STATUS_INVALID_VALUE;
  // Pointers are aligned in bytes. Dimensions and strides count elements.
  if (reinterpret_cast<uintptr_t>(a) % 128 || reinterpret_cast<uintptr_t>(b) % 128 ||
      reinterpret_cast<uintptr_t>(c) % 128 || m % 128 || n % 128 || k % 128 ||
      lda % 128 || ldb % 128 || ldc % 128 || sa % 128 || sb % 128 || sc % 128)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  return validate_context(h);
}

cublasStatus_t validate_batched(const Handle *h, int m, int n, int k,
                                const void *const *a, int lda, const void *const *b, int ldb,
                                int beta, int32_t *const *c, int ldc, int batches) {
  if (!h || !h->blas) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0 || batches <= 0 ||
      lda < k || ldb < k || ldc < m || (beta != 0 && beta != 1))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (m % 64 || n % 64 || k % 128 || lda % 128 || ldb % 128 || ldc % 64 ||
      (uintptr_t(a) | uintptr_t(b) | uintptr_t(c)) % alignof(void *))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  return validate_context(h);
}
} // namespace hyacin::intblas
