#pragma once
#include "internal.hpp"
#include <initializer_list>

#if CUBLAS_VERSION < 120900
#error "IntBLAS requires cuBLAS 12.9+ for cuBLASLt pointer-array batches"
#endif

namespace hyacin::intblas {
// Stack descriptors for column-major INT8 TN with INT32 accumulation.
// C and D share the same layout and storage.
struct LtGemm {
  cublasLtMatmulDescOpaque_t op;
  cublasLtMatrixLayoutOpaque_t a, b, c;
  cublasLtMatmulHeuristicResult_t choice;

  static cublasStatus_t layout(cublasLtMatrixLayout_t mat, cudaDataType_t type, int rows, int cols, int ld,
                               int jobs, cublasLtBatchMode_t mode, int64_t stride) {
    auto status = cublasLtMatrixLayoutInit(mat, type, rows, cols, ld);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    if (mode == CUBLASLT_BATCH_MODE_POINTER_ARRAY)
      status = cublasLtMatrixLayoutSetAttribute(mat, CUBLASLT_MATRIX_LAYOUT_BATCH_MODE, &mode, sizeof(mode));
    else if (jobs > 1)
      status = cublasLtMatrixLayoutSetAttribute(mat, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    return cublasLtMatrixLayoutSetAttribute(mat, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &jobs, sizeof(jobs));
  }

  cublasStatus_t select(const Handle *h, int m, int n, int k, int lda, int ldb, int ldc, int jobs,
                        cublasLtBatchMode_t mode, uint32_t alignment, int64_t sa = 0, int64_t sb = 0, int64_t sc = 0) {
    const cublasOperation_t trans = CUBLAS_OP_T;
    cublasLtMatmulPreferenceOpaque_t pref{};
    // A search limit only. The caller allocates the actual requested bytes.
    const uint64_t budget = 2ULL << 30;
    int count = 0;
#define LT_CHECK(call)                                      \
    do {                                                    \
      const auto status = (call);                           \
      if (status != CUBLAS_STATUS_SUCCESS) return status;    \
    } while (0)
    LT_CHECK(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    LT_CHECK(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    LT_CHECK(layout(&a, CUDA_R_8I, k, m, lda, jobs, mode, sa));
    LT_CHECK(layout(&b, CUDA_R_8I, k, n, ldb, jobs, mode, sb));
    LT_CHECK(layout(&c, CUDA_R_32I, m, n, ldc, jobs, mode, sc));
    LT_CHECK(cublasLtMatmulPreferenceInit(&pref));
    LT_CHECK(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &budget, sizeof(budget)));
    for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
      LT_CHECK(cublasLtMatmulPreferenceSetAttribute(&pref, attr, &alignment, sizeof(alignment)));
    LT_CHECK(cublasLtMatmulAlgoGetHeuristic(h->lt, &op, &a, &b, &c, &c, &pref, 1, &choice, &count));
#undef LT_CHECK
    return count ? choice.state : CUBLAS_STATUS_NOT_SUPPORTED;
  }

  cublasStatus_t run(const Handle *h, const void *left, const void *right, void *dst, int beta, void *scratch) {
    const int one = 1;
    return cublasLtMatmul(h->lt, &op, &one, left, &a, right, &b, &beta, dst, &c, dst, &c, &choice.algo,
                          scratch, choice.workspaceSize, h->stream);
  }

  // Upper SYRK can pack scratch after its pointer arrays. Standalone
  // GEMM borrows only the selected algorithm's workspace.
  cublasStatus_t submit(const Handle *h, const void *left, const void *right, void *dst, int beta) {
    void *scratch = nullptr;
    if (choice.workspaceSize &&
        cudaMallocFromPoolAsync(&scratch, choice.workspaceSize, h->mempool, h->stream) != cudaSuccess)
      return CUBLAS_STATUS_ALLOC_FAILED;
    const auto status = run(h, left, right, dst, beta, scratch);
    if (scratch && cudaFreeAsync(scratch, h->stream) != cudaSuccess && status == CUBLAS_STATUS_SUCCESS)
      return CUBLAS_STATUS_EXECUTION_FAILED;
    return status;
  }
};
} // namespace hyacin::intblas
