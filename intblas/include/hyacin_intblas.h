#pragma once

#include <stdint.h>
#include <cublasLt.h>

/* Borrowed resources, no destroy required. Treat fields as read-only.
 * Initialize on the stream's device with a non-null pool accessible for
 * reads and writes by that device. A null stream selects the default stream.
 * Keep the resources alive through stream completion. Reinitialize when
 * changing the cuBLASLt handle, stream or pool. */
typedef struct {
  cublasLtHandle_t lt;
  cudaStream_t stream;
  cudaMemPool_t mempool;
  int32_t device_id;
  int32_t sm_count;
  int32_t sm_version; /* 10 * major + minor */
} hyacin_intblas_handle_t;

#ifdef __cplusplus
extern "C" {
#endif

cublasStatus_t hyacin_intblas_init(hyacin_intblas_handle_t *handle, cublasLtHandle_t lt,
                                   cudaStream_t stream, cudaMemPool_t mempool);

/* Column-major device buffers, positive dimensions and batch_count.
 * Matrix pointers must be 128-byte aligned. For strided GEMM, dimensions, leading
 * dimensions and nonnegative batch strides must be multiples of 128 elements.
 * The batch count need not be aligned. Otherwise valid calls with unsupported
 * layouts return CUBLAS_STATUS_NOT_SUPPORTED without submitting work.
 * Use zero strides for one product. Input stride zero broadcasts a matrix.
 * C matrices must be disjoint from each other and the inputs.
 * GEMM overwrites C(m,n) = A(k,m)^T B(k,n). Upper SYRK computes A(k,n)^T A(k,n).
 * Allocate full C for SYRK, as the lower triangle may be overwritten.
 * Bound all partial and final sums to signed INT32. Success means submitted
 * on handle->stream. Keep device buffers alive through stream completion. */
/* Both INT8 GEMM layouts take split_k. Zero selects automatically (including
 * cuBLASLt). A positive value forces exactly that many nonempty partitions of
 * the K/64 stages on SM80+, including one for a direct write. See the README
 * for launch limits. FP16 GEMM does not take a split request. */
cublasStatus_t hyacin_intblas_i8_i32_gemm(
    const hyacin_intblas_handle_t *handle, int32_t m, int32_t n, int32_t k,
    const int8_t *a, int32_t lda, int64_t stride_a,
    const int8_t *b, int32_t ldb, int64_t stride_b,
    int32_t *c, int32_t ldc, int64_t stride_c, int32_t batch_count, int32_t split_k);

/* All upper SYRK calls use pointer-batched GEMM on SM80+ and require a
 * device with stream-ordered memory pool support. N, K, lda, ldc and strides
 * must be multiples of 256 elements, K <= 130816. Matrix pointers retain
 * the 128-byte alignment above. FP16 supports up to 65535 GEMM jobs per call.
 * Both precisions use handle->mempool for stream-ordered workspace. */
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

/* Device pointer arrays. C[i] = A[i]^T B[i] + beta*C[i], beta = 0 or 1.
 * The arrays must remain on device through completion and have natural
 * pointer alignment. The caller guarantees valid, 16-byte-aligned entries,
 * with disjoint outputs. No host inspection of the entries is performed.
 * M and N are multiples of 64 (FP16 M of 128), K, lda and ldb of 128, ldc of 64. */
cublasStatus_t hyacin_intblas_i8_i32_gemm_batched(
    const hyacin_intblas_handle_t *handle, int32_t m, int32_t n, int32_t k,
    const void *const *a, int32_t lda, const void *const *b, int32_t ldb,
    int32_t beta, int32_t *const *c, int32_t ldc, int32_t batch_count, int32_t split_k);

cublasStatus_t hyacin_intblas_f16_i32_gemm_batched(
    const hyacin_intblas_handle_t *handle, int32_t m, int32_t n, int32_t k,
    const void *const *a, int32_t lda, const void *const *b, int32_t ldb,
    int32_t beta, int32_t *const *c, int32_t ldc, int32_t batch_count);

#ifdef __cplusplus
}
#endif
