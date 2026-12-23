#include <hyacin_intblas.h>
#include "cute_syrk.hpp"
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)
#define CUDA(call) CHECK((call) == cudaSuccess)
#define BLAS(call) CHECK((call) == CUBLAS_STATUS_SUCCESS)

// A stream-ordered allocation, semaphore clear or free would add graph nodes.
template <class Submit>
void check_launch(cudaStream_t stream, const char *name, Submit submit) {
  cudaGraph_t graph;
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  BLAS(submit());
  CUDA(cudaStreamEndCapture(stream, &graph));
  size_t count = 0;
  CUDA(cudaGraphGetNodes(graph, nullptr, &count));
  CHECK(count == 1);
  cudaGraphNode_t node;
  CUDA(cudaGraphGetNodes(graph, &node, &count));
  cudaGraphNodeType type;
  CUDA(cudaGraphNodeGetType(node, &type));
  CHECK(type == cudaGraphNodeTypeKernel);
  std::printf("%s captured one kernel and no workspace operations\n", name);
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
  constexpr int n = 256, k = 512, batches = 4, sa = k * n, sc = n * n;
  int8_t *a;
  int32_t *c;
  CUDA(cudaMalloc(reinterpret_cast<void **>(&a), sa * batches));
  CUDA(cudaMalloc(reinterpret_cast<void **>(&c), sc * batches * sizeof(*c)));
  check_launch(stream, "CuTe", [&] {
    return hyacin::intblas::benchmark::cute_syrk(stream, n, k, a, k, sa, c, n, sc, batches);
  });
  if (h.sm_version == 86) {
    check_launch(stream, "IntBLAS SM86", [&] {
      return hyacin_intblas_i8_i32_upper_syrk(&h, n, k, a, k, sa, c, n, sc, batches);
    });
  }
  CUDA(cudaFree(c));
  CUDA(cudaFree(a));
  BLAS(cublasDestroy(blas));
  CUDA(cudaStreamDestroy(stream));
}
