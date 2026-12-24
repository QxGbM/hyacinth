#include "internal.hpp"
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)
#define CUDA(call) CHECK((call) == cudaSuccess)
#define BLAS(call) CHECK((call) == CUBLAS_STATUS_SUCCESS)

// Split-K uses one output clear and one compute kernel. No workspace nodes.
template <class Submit>
void check_launch(cudaStream_t stream, const char *name, Submit submit, size_t expected = 1) {
  cudaGraph_t graph;
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  BLAS(submit());
  CUDA(cudaStreamEndCapture(stream, &graph));
  size_t count = 0;
  CUDA(cudaGraphGetNodes(graph, nullptr, &count));
  CHECK(count == expected && count <= 2);
  cudaGraphNode_t nodes[2];
  CUDA(cudaGraphGetNodes(graph, nodes, &count));
  for (size_t i = 0; i < count; ++i) {
    cudaGraphNodeType type;
    CUDA(cudaGraphNodeGetType(nodes[i], &type));
    CHECK(type == cudaGraphNodeTypeKernel);
  }
  std::printf("%s captured %zu kernel(s) and no workspace operations\n", name, count);
  CUDA(cudaGraphDestroy(graph));
}

int main() {
  cudaStream_t stream;
  cublasHandle_t blas;
  hyacin_intblas_handle_t h{};
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  BLAS(cublasCreate(&blas));
  BLAS(cublasSetStream(blas, stream));
  BLAS(hyacin_intblas_init(&h, blas));
  constexpr int n = 1024, k = 512, batches = 4, sa = k * n, sc = n * n;
  int8_t *a;
  int32_t *c;
  CUDA(cudaMalloc(reinterpret_cast<void **>(&a), sa * batches));
  CUDA(cudaMalloc(reinterpret_cast<void **>(&c), sc * batches * sizeof(*c)));
  check_launch(stream, "IntBLAS single", [&] {
    return hyacin_intblas_i8_i32_upper_syrk(&h, n, k, a, k, 0, c, n, 0, 1);
  });
  check_launch(stream, "IntBLAS batched", [&] {
    return hyacin_intblas_i8_i32_upper_syrk(&h, n, k, a, k, sa, c, n, sc, batches);
  });
  auto split = [&](int tile, int splits) {
    return hyacin::intblas::split_syrk(&h, n, k, a, k, sa, c, n, sc, batches, tile, splits);
  };
  CHECK(split(32, 1) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(split(16, 1) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(split(64, 0) == CUBLAS_STATUS_NOT_SUPPORTED);
  CHECK(split(64, k / 64 + 1) == CUBLAS_STATUS_NOT_SUPPORTED);
  for (int tile = 64; tile <= 128; tile *= 2) {
    check_launch(stream, "CuTe direct", [&] { return split(tile, 1); });
    // Eight stages split unevenly across three partitions.
    check_launch(stream, "CuTe split-K", [&] { return split(tile, 3); }, 2);
  }
  CUDA(cudaFree(c));
  CUDA(cudaFree(a));
  BLAS(cublasDestroy(blas));
  CUDA(cudaStreamDestroy(stream));
}
