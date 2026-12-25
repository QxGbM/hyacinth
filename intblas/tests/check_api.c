#include <hyacin_intblas.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "line %d: %s\n", __LINE__, #expr); exit(1); } } while (0)
#define BLAS(call) CHECK((call) == CUBLAS_STATUS_SUCCESS)
#define CUDA(call) CHECK((call) == cudaSuccess)

enum { N = 256, K = 256, LD = K + 256, LDC = N + 256, SA = LD * N + 256, SC = LDC * N + 256, B = 3 };
static int8_t input[B * SA];
static uint16_t half_input[B * SA];
static int32_t result[B * SC];

static void verify(cudaStream_t stream, int32_t *c, int n, int batches, int upper) {
  CUDA(cudaMemcpyAsync(result, c, sizeof(result), cudaMemcpyDeviceToHost, stream));
  CUDA(cudaStreamSynchronize(stream));
  for (int b = 0; b < batches; ++b)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < (upper ? j + 1 : N); ++i) {
        int expected = 0;
        for (int t = 0; t < K; ++t)
          expected += input[b * SA + i * LD + t] * input[(upper ? b : 0) * SA + j * LD + t];
        CHECK(result[b * SC + j * LDC + i] == expected);
      }
}

// Two independent A panels, a broadcast B and unequal leading dimensions.
// Cover automatic, direct, uneven and one-stage-per-split launches.
static void check_small_gemm(const hyacin_intblas_handle_t *h, int32_t *c) {
  enum { rows = 128, lda = 8448, ldb = 8576, stride = rows * lda };
  int8_t *a, *b;
  CUDA(cudaMalloc((void **)&a, 2 * stride));
  CUDA(cudaMalloc((void **)&b, rows * ldb));
  CUDA(cudaMemsetAsync(a, 2, stride, h->stream));
  CUDA(cudaMemsetAsync(a + stride, 3, stride, h->stream));
  CUDA(cudaMemsetAsync(b, -1, rows * ldb, h->stream));
  const struct { int k, splits; } cases[] = {{2176, 0}, {8320, 0}, {2176, 1}, {8320, 7}, {2176, 2176 / 64}};
  for (size_t r = 0; r < sizeof(cases) / sizeof(cases[0]); ++r) {
    CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), h->stream));
    const int k = cases[r].k;
    BLAS(hyacin_intblas_i8_i32_gemm(h, rows, rows, k, a, lda, stride, b, ldb, 0, c, LDC, SC, 2, cases[r].splits));
    CUDA(cudaMemcpyAsync(result, c, sizeof(result), cudaMemcpyDeviceToHost, h->stream));
    CUDA(cudaStreamSynchronize(h->stream));
    for (int batch = 0; batch < B; ++batch)
      for (int i = 0; i < SC; ++i) {
        int active = batch < 2 && i / LDC < rows && i % LDC < rows;
        CHECK(result[batch * SC + i] == (active ? -(batch + 2) * k : 0x55555555));
      }
  }
  CUDA(cudaFree(a));
  CUDA(cudaFree(b));
}

// Broadcast across a partial wave and verify padding outside each output.
static void check_diagonal_tiles(const hyacin_intblas_handle_t *h) {
  enum { ld = 16640 };
  const int batches = h->sm_count / 3 + 1;
  const size_t bytes = (size_t)batches * SC * sizeof(int32_t);
  int8_t *a;
  int32_t *c, *host = malloc(bytes);
  CHECK(host != NULL);
  CUDA(cudaMalloc((void **)&a, ld * N));
  CUDA(cudaMalloc((void **)&c, bytes));
  CUDA(cudaMemsetAsync(a, 2, ld * N / 2, h->stream));
  CUDA(cudaMemsetAsync(a + ld * N / 2, -3, ld * N / 2, h->stream));
  const int lengths[] = {1024, 8448, 16640};
  for (int r = 0; r < 3; ++r) {
    int k = lengths[r];
    CUDA(cudaMemsetAsync(c, 0x55, bytes, h->stream));
    BLAS(hyacin_intblas_i8_i32_upper_syrk(h, N, k, a, ld, 0, c, LDC, SC, batches));
    CUDA(cudaMemcpyAsync(host, c, bytes, cudaMemcpyDeviceToHost, h->stream));
    CUDA(cudaStreamSynchronize(h->stream));
    for (int batch = 0; batch < batches; ++batch)
      for (int i = 0; i < SC; ++i) {
        int row = i % LDC, col = i / LDC;
        int32_t value = host[batch * SC + i];
        if (row >= N || col >= N)
          CHECK(value == 0x55555555);
        else if (row <= col)
          CHECK(value == k * (row < 128 ? 2 : -3) * (col < 128 ? 2 : -3));
      }
  }
  CUDA(cudaFree(c));
  CUDA(cudaFree(a));
  free(host);
}

int main(void) {
  cudaStream_t stream;
  cublasHandle_t blas;
  hyacin_intblas_handle_t h;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  BLAS(cublasCreate(&blas));
  BLAS(cublasSetStream(blas, stream));
  cudaMemPool_t pool;
  int device;
  struct cudaDeviceProp prop;
  CUDA(cudaGetDevice(&device));
  CUDA(cudaGetDeviceProperties(&prop, device));
  CUDA(cudaDeviceGetDefaultMemPool(&pool, device));
  BLAS(hyacin_intblas_init(&h, blas, pool));
  CHECK(h.device_id == device && h.stream == stream && h.blas == blas && h.mempool == pool);
  CHECK(hyacin_intblas_init(&h, blas, NULL) == CUBLAS_STATUS_INVALID_VALUE);
  CHECK(h.mempool == pool && h.stream == stream);
  CHECK(h.sm_count == prop.multiProcessorCount && h.sm_version == 10 * prop.major + prop.minor);

  int8_t *a;
  uint16_t *x;
  int32_t *c;
  CUDA(cudaMalloc((void **)&a, sizeof(input)));
  CUDA(cudaMalloc((void **)&x, sizeof(half_input)));
  CUDA(cudaMalloc((void **)&c, sizeof(result)));
  uint32_t seed = 42;
  for (int i = 0; i < B * SA; ++i) {
    seed = 1664525u * seed + 1013904223u;
    input[i] = seed >> 31 ? -1 : 1;
    half_input[i] = input[i] < 0 ? 0xbc00 : 0x3c00;
  }
  CUDA(cudaMemcpyAsync(a, input, sizeof(input), cudaMemcpyHostToDevice, stream));
  CUDA(cudaMemcpyAsync(x, half_input, sizeof(half_input), cudaMemcpyHostToDevice, stream));
  BLAS(hyacin_intblas_i8_i32_gemm(&h, N, 128, K, a, LD, 0, a, LD, 0, c, LDC, 0, 1, 0));
  verify(stream, c, 128, 1, 0);
  CHECK(hyacin_intblas_i8_i32_gemm(&h, N, N, K, a, LD, SA, a, LD, 0, c, LDC, SC, B, -1)
        == CUBLAS_STATUS_INVALID_VALUE);
  CHECK(hyacin_intblas_i8_i32_gemm(&h, N, N, K, a, LD, SA, a, LD, 0, c, LDC, SC, B, K / 64 + 1)
        == CUBLAS_STATUS_INVALID_VALUE);
  CHECK(hyacin_intblas_i8_i32_gemm(&h, N, N, K, a, LD, SA, a, LD, 0, c, LDC, SC, 32768, 2)
        == CUBLAS_STATUS_NOT_SUPPORTED);
  check_small_gemm(&h, c);
  check_diagonal_tiles(&h);
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  for (int split_k = 0; split_k <= 3; ++split_k) {
    BLAS(hyacin_intblas_i8_i32_gemm(&h, N, 128, K, a, LD, SA, a, LD, 0, c, LDC, SC, B, split_k));
    verify(stream, c, 128, B, 0);
  }
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  BLAS(hyacin_intblas_f16_i32_gemm(&h, N, 128, K, x, LD, SA, x, LD, 0, c, LDC, SC, B));
  verify(stream, c, 128, B, 0);
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  BLAS(hyacin_intblas_f16_i32_gemm(&h, N, N, K, x, LD, SA, x, LD, 0, c, LDC, SC, B));
  verify(stream, c, N, B, 0);
  for (int count = 1; count <= B; count += 2) {
    CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
    // Repeated calls must overwrite C without touching padding or batch gaps.
    for (int repeat = 0; repeat < 2; ++repeat) {
      BLAS(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c, LDC, SC, count));
      verify(stream, c, N, count, 1);
    }
    for (int b = 0; b < count; ++b)
      for (int i = 0; i < SC; ++i)
        if (i / LDC >= N || i % LDC >= N) CHECK(result[b * SC + i] == 0x55555555);
  }
  BLAS(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, 0, c, LDC, SC, B));
  verify(stream, c, N, 1, 1);
  for (int b = 1; b < B; ++b)
    for (int j = 0; j < N; ++j)
      for (int i = 0; i <= j; ++i) CHECK(result[b * SC + j * LDC + i] == result[j * LDC + i]);
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, 128, K, a, LD, SA, c, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_f16_i32_upper_syrk(&h, N, 128, x, LD, SA, c, LDC, SC, B)
        == CUBLAS_STATUS_NOT_SUPPORTED);
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  BLAS(hyacin_intblas_f16_i32_upper_syrk(&h, N, K, x, LD, SA, c, LDC, SC, B));
  verify(stream, c, N, B, 1);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c, LDC, 0, B) == CUBLAS_STATUS_INVALID_VALUE);
  CHECK(hyacin_intblas_f16_i32_upper_syrk(&h, N, 32, x, LD, SA, c, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  // Each layout is otherwise valid, including 64-byte aligned subviews.
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, 64, K, a, LD, SA, c, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, 128, a, LD, SA, c, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a + 64, LD, SA, c, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c + 16, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD - 128, SA, c, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA - 128, c, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c, LDC - 128, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c, LDC, SC - 128, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_i8_i32_gemm(&h, N, N, K, a, LD, SA, a + 64, LD, 0, c, LDC, SC, B, 0)
        == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(hyacin_intblas_f16_i32_gemm(&h, N, N, K, x, LD, SA, x + 32, LD, 0, c, LDC, SC, B)
        == CUBLAS_STATUS_NOT_SUPPORTED);
  BLAS(cublasSetStream(blas, NULL));
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c, LDC, SC, B) == CUBLAS_STATUS_INVALID_VALUE);
  BLAS(hyacin_intblas_init(&h, blas, pool));
  CHECK(h.stream == NULL && h.mempool == pool);
  CUDA(cudaFree(c));
  CUDA(cudaFree(x));
  CUDA(cudaFree(a));
  BLAS(cublasDestroy(blas));
  CUDA(cudaStreamDestroy(stream));
  return 0;
}
