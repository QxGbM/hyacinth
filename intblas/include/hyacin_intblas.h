#pragma once

#include <stdint.h>
#include <cublas_v2.h>

/* Borrowed resources, no destroy required. Treat fields as read-only.
 * Initialize on the cuBLAS handle's device. Reinitialize after changing its
 * stream. Keep the handle in host pointer mode and valid through submission. */
typedef struct {
  cublasHandle_t blas;
  cudaStream_t stream;
  int32_t device_id;
  int32_t sm_count;
  int32_t sm_version; /* 10 * major + minor */
} hyacin_intblas_handle_t;

#ifdef __cplusplus
extern "C" {
#endif

cublasStatus_t hyacin_intblas_init(hyacin_intblas_handle_t *handle, cublasHandle_t blas);

/* Column-major device buffers, positive dimensions and batch_count.
 * Matrix pointers must be 128-byte aligned. Matrix dimensions, leading
 * dimensions and nonnegative batch strides must be multiples of 128 elements.
 * The batch count need not be aligned. Otherwise valid calls with unsupported
 * layouts return CUBLAS_STATUS_NOT_SUPPORTED without submitting work.
 * Use zero strides for one product. Input stride zero broadcasts a matrix.
 * C matrices must be disjoint from each other and the inputs.
 * GEMM overwrites C(m,n) = A(k,m)^T B(k,n). Upper SYRK computes A(k,n)^T A(k,n).
 * Allocate full C for SYRK, as the lower triangle may be overwritten.
 * Bound all partial and final sums to signed INT32. Success means submitted
 * on handle->stream. Keep device buffers alive through stream completion. */
cublasStatus_t hyacin_intblas_i8_i32_gemm(
    const hyacin_intblas_handle_t *handle, int32_t m, int32_t n, int32_t k,
    const int8_t *a, int32_t lda, int64_t stride_a,
    const int8_t *b, int32_t ldb, int64_t stride_b,
    int32_t *c, int32_t ldc, int64_t stride_c, int32_t batch_count);

/* Upper SYRK requires SM80+, n / 64 <= 65535 and batch_count <= 65535. */
cublasStatus_t hyacin_intblas_i8_i32_upper_syrk(
    const hyacin_intblas_handle_t *handle, int32_t n, int32_t k,
    const int8_t *a, int32_t lda, int64_t stride_a,
    int32_t *c, int32_t ldc, int64_t stride_c, int32_t batch_count);

/* FP16 buffers contain integers in [-512, 512]. The void
 * pointers allow C callers without a CUDA half type.
 * Accumulate across segments in INT32. */
cublasStatus_t hyacin_intblas_f16_i32_gemm(
    const hyacin_intblas_handle_t *handle, int32_t m, int32_t n, int32_t k,
    const void *a, int32_t lda, int64_t stride_a,
    const void *b, int32_t ldb, int64_t stride_b,
    int32_t *c, int32_t ldc, int64_t stride_c, int32_t batch_count);

cublasStatus_t hyacin_intblas_f16_i32_upper_syrk(
    const hyacin_intblas_handle_t *handle, int32_t n, int32_t k,
    const void *a, int32_t lda, int64_t stride_a,
    int32_t *c, int32_t ldc, int64_t stride_c, int32_t batch_count);

#ifdef __cplusplus
}
#endif
