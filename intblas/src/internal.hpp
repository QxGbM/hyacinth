#pragma once
#include <hyacin_intblas.h>

namespace hyacin::intblas {
using Handle = hyacin_intblas_handle_t;

cublasStatus_t validate(const Handle *h, int m, int n, int k,
                        const void *a, int lda, int64_t sa, const void *b, int ldb, int64_t sb,
                        int32_t *c, int ldc, int64_t sc, int batches);
cublasStatus_t split_syrk(const Handle *h, int n, int k, const int8_t *a, int lda, int64_t sa,
                          int32_t *c, int ldc, int64_t sc, int batches, int tile, int splits);
} // namespace hyacin::intblas
