#include <hyacin_intblas.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "line %d: %s\n", __LINE__, #expr); exit(1); } } while (0)
#define BLAS(call) CHECK((call) == CUBLAS_STATUS_SUCCESS)
#define CUDA(call) CHECK((call) == cudaSuccess)

enum { N = 128, K = 256, LD = K + 16, LDC = N + 8, SA = LD * N + 32, SC = LDC * N + 16, B = 3 };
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

int main(void) {
  cudaStream_t stream;
  cublasHandle_t blas;
  hyacin_intblas_handle_t h;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  BLAS(cublasCreate(&blas));
  BLAS(cublasSetStream(blas, stream));
  BLAS(hyacin_intblas_init(&h, blas));
  int device;
  struct cudaDeviceProp prop;
  CUDA(cudaGetDevice(&device));
  CUDA(cudaGetDeviceProperties(&prop, device));
  CHECK(h.device_id == device && h.stream == stream && h.blas == blas);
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
  BLAS(hyacin_intblas_i8_i32_gemm(&h, N, 96, K, a, LD, 0, a, LD, 0, c, LDC, 0, 1));
  verify(stream, c, 96, 1, 0);
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  BLAS(hyacin_intblas_i8_i32_gemm(&h, N, 96, K, a, LD, SA, a, LD, 0, c, LDC, SC, B));
  verify(stream, c, 96, B, 0);
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  BLAS(hyacin_intblas_f16_i32_gemm(&h, N, 96, K, x, LD, SA, x, LD, 0, c, LDC, SC, B));
  verify(stream, c, 96, B, 0);
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  BLAS(hyacin_intblas_f16_i32_gemm(&h, N, N, K, x, LD, SA, x, LD, 0, c, LDC, SC, B));
  verify(stream, c, N, B, 0);
  for (int count = 1; count <= B; count += 2) {
    CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
    BLAS(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c, LDC, SC, count));
    verify(stream, c, N, count, 1);
  }
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  BLAS(hyacin_intblas_i8_i32_upper_syrk(&h, 96, K, a, LD, SA, c, LDC, SC, B));
  verify(stream, c, 96, B, 1);
  CUDA(cudaMemsetAsync(c, 0x55, sizeof(result), stream));
  BLAS(hyacin_intblas_f16_i32_upper_syrk(&h, N, K, x, LD, SA, c, LDC, SC, B));
  verify(stream, c, N, B, 1);
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c, LDC, 0, B) == CUBLAS_STATUS_INVALID_VALUE);
  CHECK(hyacin_intblas_f16_i32_upper_syrk(&h, N, 32, x, LD, SA, c, LDC, SC, B) == CUBLAS_STATUS_NOT_SUPPORTED);
  BLAS(cublasSetStream(blas, NULL));
  CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, N, K, a, LD, SA, c, LDC, SC, B) == CUBLAS_STATUS_INVALID_VALUE);
  BLAS(hyacin_intblas_init(&h, blas));
  CHECK(h.stream == NULL);
  CUDA(cudaFree(c));
  CUDA(cudaFree(x));
  CUDA(cudaFree(a));
  BLAS(cublasDestroy(blas));
  CUDA(cudaStreamDestroy(stream));
  return 0;
}
