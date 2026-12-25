#include <cutlass/gemm/device/gemm.h>
#include <hyacin_intblas.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using namespace cutlass::gemm;
constexpr int segment = 256;

// The epilogue converts each FP32 fragment to INT32 before adding the prior D.
using IntAdd = cutlass::epilogue::thread::LinearCombination<int32_t, 4, float, int32_t>;
using Split = device::Gemm<Half, Row, Half, Col, int32_t, Col, float, cutlass::arch::OpClassTensorOp,
                           cutlass::arch::Sm80, GemmShape<128, 128, 32>, GemmShape<64, 64, 32>,
                           GemmShape<16, 8, 16>, IntAdd, threadblock::GemmIdentityThreadblockSwizzle<>, 3, 8,
                           8, true, cutlass::arch::OpMultiplyAdd>;

static void check(cudaError_t s) {
  if (s != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(s));
    std::exit(2);
  }
}
static void check(cutlass::Status s) {
  if (s != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "%s\n", cutlassGetStatusString(s));
    std::exit(2);
  }
}
static void check(cublasStatus_t s) {
  if (s != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s\n", cublasGetStatusName(s));
    std::exit(2);
  }
}

template <class T> T *alloc(size_t count) {
  T *p;
  check(cudaMalloc(&p, count * sizeof(T)));
  return p;
}

static bool run(const hyacin_intblas_handle_t &handle, cublasHandle_t blas, int m, int n, int k) {
  auto a = alloc<int8_t>(m * k), b = alloc<int8_t>(n * k);
  auto ah = alloc<Half>(m * k), bh = alloc<Half>(n * k);
  auto d = alloc<int32_t>(m * n);
  unsigned seed = 123;
  auto init = [&](int8_t *x, Half *h, int rows) {
    std::vector<int8_t> v(rows * k);
    std::vector<Half> w(rows * k);
    for (int i = 0; i < rows * k; ++i) {
      seed = seed * 1664525u + 1013904223u;
      v[i] = int(seed >> 24) - 128;
      // Dot (0,0) = 2^24 + 1. A single FP32 result cannot represent it.
      if (i < k)
        v[i] = i < 1024 ? -128 : int(i == 1024);
      if (i / k == 1)
        v[i] = -128;
      w[i] = Half(float(v[i]));
    }
    check(cudaMemcpy(x, v.data(), v.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(h, w.data(), w.size() * sizeof(Half), cudaMemcpyHostToDevice));
  };
  init(a, ah, m);
  init(b, bh, n);
  int one = 1, zero = 0;
  check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, a, CUDA_R_8I, k, b, CUDA_R_8I, k, &zero,
                     d, CUDA_R_32I, m, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
  std::vector<int32_t> ref(m * n), got(m * n);
  size_t bytes = ref.size() * sizeof(int32_t);
  check(cudaMemcpy(ref.data(), d, bytes, cudaMemcpyDeviceToHost));
  auto verify = [&](const char *name) {
    check(cudaMemcpy(got.data(), d, bytes, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < m * n; ++i)
      bad += ref[i] != got[i];
    std::printf("%dx%dx%d %s mismatches=%d/%d unit-test=%d max-dot=%d\n", m, n, k, name, bad, m * n, got[0],
                got[m + 1]);
    return !bad && got[0] == 16777217 && got[m + 1] == k * 16384;
  };
  check(cudaMemset(d, 0x55, bytes));
  Split op;
  Split::Arguments args({m, n, k}, {ah, k}, {bh, k}, {d, m}, {d, m}, {1, 0}, k / segment);
  check(op.can_implement(args));
  auto workspace = alloc<char>(op.get_workspace_size(args));
  check(op(args, workspace));
  bool ok = verify("serial-split-K");
  check(cudaMemset(d, 0x55, bytes));
  check(hyacin_intblas_f16_i32_gemm(&handle, m, n, k, ah, k, 0, bh, k, 0, d, m, 0, 1));
  ok = verify("CuTe-f16-i32-gemm") && ok;
  check(cudaFree(workspace));
  check(cudaFree(d));
  check(cudaFree(bh));
  check(cudaFree(ah));
  check(cudaFree(b));
  check(cudaFree(a));
  return ok;
}

// The first 64 products sum to +/-2^24. The next tile adds one unit
// that would be lost if the FP32 accumulator survived across tiles.
static bool check_wide(const hyacin_intblas_handle_t &h, int n, int k, int offset) {
  const int ld = k + 256, ldc = n + 256;
  std::vector<Half> input(offset + n * ld, Half(0));
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < k; ++i) {
      int value = i < 64 ? 512 : int(i == 64) + 2 * int(i == 128);
      input[offset + j * ld + i] = Half(j % 2 ? -value : value);
    }
  }
  auto a = alloc<Half>(input.size());
  auto c = alloc<int32_t>(ldc * n);
  check(cudaMemcpy(a, input.data(), input.size() * sizeof(Half), cudaMemcpyHostToDevice));
  std::vector<int32_t> result(ldc * n);
  int bad = 0;
  for (bool upper : {false, true}) {
    check(cudaMemset(c, 0x55, result.size() * sizeof(int32_t)));
    if (upper && (n % 256 || k % 256)) continue;
    if (upper)
      check(hyacin_intblas_f16_i32_upper_syrk(&h, n, k, a + offset, ld, 0, c, ldc, 0, 1));
    else
      check(hyacin_intblas_f16_i32_gemm(&h, n, n, k, a + offset, ld, 0, a + offset, ld, 0, c, ldc, 0, 1));
    check(cudaMemcpy(result.data(), c, result.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int dot = (1 << 24) + int(k > 64) + 4 * int(k > 128);
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < (upper ? j + 1 : n); ++i)
        bad += result[j * ldc + i] != ((i + j) % 2 ? -dot : dot);
      for (int i = n; i < ldc; ++i)
        bad += result[j * ldc + i] != 0x55555555;
    }
  }
  check(cudaFree(c));
  check(cudaFree(a));
  std::printf("wide FP16 N=%d K=%d offset=%d mismatches=%d\n", n, k, offset, bad);
  return bad == 0;
}

int main() {
  cublasHandle_t blas;
  check(cublasCreate(&blas));
  int device;
  cudaMemPool_t pool;
  check(cudaGetDevice(&device));
  check(cudaDeviceGetDefaultMemPool(&pool, device));
  hyacin_intblas_handle_t h{};
  cublasLtHandle_t lt;
  check(cublasLtCreate(&lt));
  check(hyacin_intblas_init(&h, lt, nullptr, pool));
  bool ok = run(h, blas, 256, 384, 8192) && run(h, blas, 128, 256, 65536) && run(h, blas, 8192, 8192, 8192);
  ok = check_wide(h, 128, 128, 0) && check_wide(h, 256, 256, 64) && check_wide(h, 4352, 256, 0) && ok;
  check(cublasLtDestroy(lt));
  check(cublasDestroy(blas));
  return ok ? 0 : 1;
}
