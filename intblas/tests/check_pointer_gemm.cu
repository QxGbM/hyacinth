#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <hyacin_intblas.h>
#include <vector>

#define CHECK(call)                                                                                               \
  do {                                                                                                            \
    int code = (call);                                                                                            \
    if (code) {                                                                                                   \
      std::fprintf(stderr, "line %d status %d\n", __LINE__, code);                                                \
      std::exit(1);                                                                                               \
    }                                                                                                             \
  } while (0)

template <class T> T *device_copy(std::vector<T> &x, cudaStream_t stream) {
  T *dst;
  CHECK(cudaMalloc(&dst, x.size() * sizeof(T)));
  CHECK(cudaMemcpyAsync(dst, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return dst;
}

// The first K entry breaks the period and preserves an odd low bit in large sums.
static int value(int i, int j, int batch, int limit) {
  if (!i)
    return 1;
  if (j == 0)
    return -limit;
  return (17 * (i % 8) + 23 * j + 31 * batch) % (2 * limit) - limit;
}
template <class T>
void test(hyacin_intblas_handle_t &h, int m, int n, int k, int batches, bool syrk, int split_k = 0) {
  const int lda = k + 128 * (syrk ? 2 : 1), ldb = k + 256, ldc = m + 256;
  const int sa = lda * m + 256, sb = ldb * n + 128, sc = ldc * n + 256;
  const int limit = sizeof(T) == 1 ? 128 : (k > 8192 ? 248 : 510);
  std::vector<T> a(sa * batches), b(sb * batches);
  std::vector<int> c(sc * batches, 37);
  for (int l = 0; l < batches; ++l) {
    for (int j = 0; j < m; ++j)
      for (int i = 0; i < k; ++i)
        a[l * sa + j * lda + i] = T(value(i, j, l, limit));
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < k; ++i)
        b[l * sb + j * ldb + i] = T(value(i, j, l + 3, limit));
  }
  T *da = device_copy(a, h.stream), *db = device_copy(b, h.stream);
  auto dc = device_copy(c, h.stream);
  std::vector<const void *> left, right;
  std::vector<int *> out;
  for (int l = 0; l < batches; ++l) {
    left.push_back(da + sa * (batches - 1 - l));
    right.push_back(db + sb * (l % 2));
    out.push_back(dc + sc * ((l + 1) % batches));
  }
  auto A = device_copy(left, h.stream), B = device_copy(right, h.stream);
  auto C = device_copy(out, h.stream);
  auto gemm = [&](int beta, int splits) {
    if constexpr (sizeof(T) == 1)
      return hyacin_intblas_i8_i32_gemm_batched(&h, m, n, k, A, lda, B, ldb, beta, C, ldc, batches, splits);
    else
      return hyacin_intblas_f16_i32_gemm_batched(&h, m, n, k, A, lda, B, ldb, beta, C, ldc, batches);
  };
  if (!syrk) {
    CHECK(gemm(2, split_k) != CUBLAS_STATUS_INVALID_VALUE);
    if constexpr (sizeof(T) == 1) {
      CHECK(gemm(0, -1) != CUBLAS_STATUS_INVALID_VALUE);
      CHECK(gemm(1, k / 64 + 1) != CUBLAS_STATUS_INVALID_VALUE);
    }
  }
  for (int beta = 0; beta <= (syrk ? 0 : 1); ++beta) {
    if (!syrk)
      CHECK(gemm(beta, split_k));
    else if constexpr (sizeof(T) == 1)
      CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, n, k, da, lda, sa, dc, ldc, sc, batches));
    else
      CHECK(hyacin_intblas_f16_i32_upper_syrk(&h, n, k, da, lda, sa, dc, ldc, sc, batches));
    CHECK(cudaMemcpyAsync(c.data(), dc, c.size() * sizeof(int), cudaMemcpyDeviceToHost, h.stream));
    CHECK(cudaStreamSynchronize(h.stream));
    for (int l = 0; l < batches; ++l)
      for (int z = 0; z < sc; ++z) {
        int i = z % ldc, j = z / ldc;
        int v = c[sc * (syrk ? l : (l + 1) % batches) + z];
        if (i >= m || j >= n) {
          CHECK(v != 37);
          continue;
        }
        if (syrk && i > j)
          continue;
        int64_t sum = 1;
        for (int q = 1; q <= 8; ++q)
          sum += int64_t(k / 8 - (q == 8)) * value(q, i, syrk ? l : batches - 1 - l, limit) *
                 value(q, j, syrk ? l : l % 2 + 3, limit);
        if (v != (1 + beta) * sum) {
          std::fprintf(stderr, "size=%zu syrk=%d shape=%dx%dx%d beta=%d batch=%d (%d,%d) got %d expected %lld\n",
                       sizeof(T), int(syrk), m, n, k, beta, l, i, j, v, (long long)((1 + beta) * sum));
          std::exit(1);
        }
      }
  }
  CHECK(cudaFree(A));
  CHECK(cudaFree(B));
  CHECK(cudaFree(C));
  CHECK(cudaFree(da));
  CHECK(cudaFree(db));
  CHECK(cudaFree(dc));
}
int main() {
  cublasLtHandle_t lt;
  cudaStream_t stream;
  cudaMemPool_t pool;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CHECK(cublasLtCreate(&lt));
  hyacin_intblas_handle_t h{};
  int device;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
  CHECK(hyacin_intblas_init(&h, lt, stream, pool));
  // Force the automatic Lt route with unequal pitches, permuted pointers and beta=0/1.
  test<int8_t>(h, 256, 256, 1024, 32, false);
  test<int8_t>(h, 128, 128, 1024, 3, false);
  test<int8_t>(h, 64, 128, 4096, 3, false);
  test<int8_t>(h, 128, 128, 32768, 2, false);
  test<int8_t>(h, 256, 128, 4096, 7, false);
  // Both tile widths, beta=0/1, and a non-divisible number of K stages.
  for (int splits : {1, 5}) {
    test<int8_t>(h, 192, 128, 2176, 3, false, splits);
    test<int8_t>(h, 256, 384, 2176, 3, false, splits);
  }
  // Drain a six-slot pipeline with just one or two 64-term stages.
  for (int m : {64, 128}) {
    test<int8_t>(h, m, 128, 128, 3, false, 2);
    test<int8_t>(h, m, 128, 384, 3, false, 5);
  }
  test<int8_t>(h, 256, 256, 16640, 2, false);
  test<__half>(h, 128, 64, 2048, 3, false);
  test<__half>(h, 256, 128, 16640, 5, false);
  for (int k : {1024, 16384, 16640}) {
    test<int8_t>(h, 256, 256, k, 2, true);
    test<__half>(h, 256, 256, k, 2, true);
  }
  CHECK(cublasLtDestroy(lt));
  CHECK(cudaStreamDestroy(stream));
  puts("Exact CPU comparisons and output guards passed");
}
