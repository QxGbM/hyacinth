#pragma once
#include <hyacin_intblas.h>

namespace hyacin::intblas {
using Handle = hyacin_intblas_handle_t;

cublasStatus_t validate_batched(const Handle *h, int m, int n, int k,
                                const void *const *a, int lda, const void *const *b, int ldb,
                                int beta, int32_t *const *c, int ldc, int batches);
cublasStatus_t validate(const Handle *h, int m, int n, int k,
                        const void *a, int lda, int64_t sa, const void *b, int ldb, int64_t sb,
                        int32_t *c, int ldc, int64_t sc, int batches);
} // namespace hyacin::intblas
