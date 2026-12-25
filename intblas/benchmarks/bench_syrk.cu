#include "pointer_syrk.hpp"
#include <functional>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

static void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s\n", cublasGetStatusName(status));
    std::exit(1);
  }
}

struct Problem {
  int m, n, batches;
  int64_t sa, sc;
  int8_t *a;
  int32_t *ref, *out;
  cublasHandle_t handle;

  // Match Hyacin's original blocked cuBLAS baseline, starting with the remainder.
  void blocked() const {
    const int one = 1, zero = 0;
    for (int j = 0; j < n;) {
      int width = (j == 0 && n % 512) ? n % 512 : 512;
      check(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, j + width, width, m, &one, a, CUDA_R_8I, m,
                                       sa, a + int64_t(j) * m, CUDA_R_8I, m, sa, &zero, ref + int64_t(j) * n,
                                       CUDA_R_32I, n, sc, batches, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
      j += width;
    }
  }
};

struct Method {
  const char *name;
  std::function<void()> run;
  int64_t products; // output dot products per batch, including redundant work
  std::vector<float> times;
};

int main(int argc, char **argv) try {
  const int m = argc > 1 ? std::stoi(argv[1]) : 65536;
  const int n = argc > 2 ? std::stoi(argv[2]) : 2048;
  const int batches = argc > 3 ? std::stoi(argv[3]) : 4;
  const int rounds = argc > 4 ? std::stoi(argv[4]) : 24;
  const bool pointer_override = argc == 8;
  if ((argc > 5 && !pointer_override) || m <= 0 || m % 256 || m > 130816 ||
      n <= 0 || n % 256 || n > 32768 || batches < 1 || batches > 65535 || rounds < 1 || rounds > 1000) {
    std::fprintf(stderr, "usage: bench_syrk [K (256-aligned <=130816) N (256-aligned <=32768) batches rounds [tile_m tile_n parts]]\n");
    return 2;
  }
  const int64_t sa = int64_t(m) * n, sc = int64_t(n) * n;
  Problem p{m, n, batches, sa, sc};
  cudaDeviceProp gpu{};
  check(cudaGetDeviceProperties(&gpu, 0));
  std::printf("%s K=%d N=%d batches=%d rounds=%d\n", gpu.name, m, n, batches, rounds);
  check(cublasCreate(&p.handle));
  cudaMemPoolProps props{};
  props.allocType = cudaMemAllocationTypePinned;
  props.location.type = cudaMemLocationTypeDevice;
  check(cudaGetDevice(&props.location.id));
  cudaMemPool_t pool;
  check(cudaMemPoolCreate(&pool, &props));
  hyacin_intblas_handle_t h{};
  cublasLtHandle_t lt;
  check(cublasLtCreate(&lt));
  check(hyacin_intblas_init(&h, lt, nullptr, pool));
  const int tm = pointer_override ? std::stoi(argv[5]) : 0;
  const int tn = pointer_override ? std::stoi(argv[6]) : 0;
  const int parts = pointer_override ? std::stoi(argv[7]) : 0;
  const auto joint = hyacin::intblas::int8_pointer_plan(h, n, m, batches, tm, tn, parts);
  const auto &plan = joint.outer;
  if (!plan.tiles || (pointer_override && (!tm || !tn))) {
    std::fprintf(stderr, "Invalid pointer SYRK plan. Use 256-aligned K and N, then tile_m tile_n parts.\n");
    return 2;
  }
  check(cudaMalloc(&p.a, sa * batches));
  check(cudaMalloc(&p.ref, sc * batches * sizeof(int32_t)));
  check(cudaMalloc(&p.out, sc * batches * sizeof(int32_t)));
  std::vector<int8_t> input(sa);
  uint32_t seed = 42;
  for (int b = 0; b < batches; ++b) {
    for (auto &x : input) {
      seed = 1664525u * seed + 1013904223u;
      x = int(seed >> 24) - 128;
    }
    // Column zero has squared norm 2^24+1, lost by an FP32 epilogue.
    if (m > 1024) {
      std::fill_n(input.begin(), m, int8_t{0});
      std::fill_n(input.begin(), 1024, int8_t{-128});
      input[1024] = 1;
    }
    check(cudaMemcpy(p.a + b * sa, input.data(), sa, cudaMemcpyHostToDevice));
  }

  // cuBLAS panel dimensions are known, its internal MMA padding is opaque.
  int64_t blocked = 0;
  for (int end = n; end > 0; end -= 512)
    blocked += int64_t(end) * std::min(end, 512);
  uint64_t threshold = UINT64_MAX;
  check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
  // Warm the pool outside all timing. Sized for automatic splits on SM86.
  void *warm = nullptr;
  check(cudaMallocFromPoolAsync(&warm, 256ULL << 20, pool, h.stream));
  check(cudaFreeAsync(warm, h.stream));
  std::printf("Pointer tile=%dx%d jobs=%d K=%d*%d+%d*%d inner=%s\n", plan.m, plan.n, plan.tiles * batches,
              plan.b1, plan.k1, plan.b2, plan.k2, joint.use_lt ? "cuBLASLt" : std::to_string(joint.inner_splits).c_str());
  std::vector<Method> methods{{"cuBLAS-512", [&] { p.blocked(); }, blocked}};
  methods.push_back({pointer_override ? "IntBLAS-forced" : "IntBLAS-auto", [&] {
    if (pointer_override)
      check(hyacin::intblas::pointer_syrk(&h, n, m, p.a, m, sa, p.out, n, sc, batches, tm, tn, parts));
    else
      check(hyacin_intblas_i8_i32_upper_syrk(&h, n, m, p.a, m, sa, p.out, n, sc, batches));
  }, int64_t(plan.tiles) * plan.m * plan.n});
  p.blocked();
  std::vector<int32_t> ref(sc), out(sc);
  for (size_t t = 1; t < methods.size(); ++t) {
    check(cudaMemset(p.out, 0x80, sc * batches * sizeof(int32_t)));
    methods[t].run();
    int64_t wrong = 0;
    for (int b = 0; b < batches; ++b) {
      check(cudaMemcpy(ref.data(), p.ref + b * sc, sc * sizeof(int32_t), cudaMemcpyDeviceToHost));
      check(cudaMemcpy(out.data(), p.out + b * sc, sc * sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (m > 1024 && ref[0] != 16777217) {
        std::fprintf(stderr, "batch=%d cuBLAS precision check failed: %d\n", b, ref[0]);
        return 1;
      }
      for (int j = 0; j < n; ++j)
        for (int i = 0; i <= j; ++i) {
          int idx = j * n + i;
          if (ref[idx] != out[idx] && ++wrong == 1)
            std::fprintf(stderr, "batch=%d (%d,%d) expected %d got %d\n", b, i, j, ref[idx], out[idx]);
        }
    }
    std::printf("%s mismatches=%lld / %lld\n", methods[t].name, (long long)wrong, 1LL * n * (n + 1) / 2 * batches);
    if (wrong)
      return 1;
  }

  cudaEvent_t start, end;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&end));
  // Rotate the order between rounds. Transfers and validation are outside the timing.
  for (int r = 0; r < rounds + 3; ++r) {
    for (size_t i = 0; i < methods.size(); ++i) {
      auto &method = methods[(i + r) % methods.size()];
      check(cudaEventRecord(start));
      method.run();
      check(cudaEventRecord(end));
      check(cudaEventSynchronize(end));
      float ms;
      check(cudaEventElapsedTime(&ms, start, end));
      if (r >= 3)
        method.times.push_back(ms);
    }
  }
  double baseline = 0;
  for (auto &method : methods) {
    auto &times = method.times;
    std::sort(times.begin(), times.end());
    double ms = (times[(rounds - 1) / 2] + times[rounds / 2]) * 0.5;
    if (!baseline)
      baseline = ms;
    const double scale = 2.0 * m * batches / ms / 1.e9;
    const int64_t useful = int64_t(n) * (n + 1) / 2;
    std::printf("%-22s median %.3f ms [%.3f, %.3f] %.2f %s TOPS %.2f useful TOPS %.3fx\n",
                method.name, ms, times.front(), times.back(), scale * method.products,
                &method == &methods.front() ? "panel" : "computed", scale * useful, baseline / ms);
  }
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(end));
  check(cudaFree(p.a));
  check(cudaFree(p.ref));
  check(cudaFree(p.out));
  check(cudaMemPoolDestroy(pool));
  check(cublasLtDestroy(lt));
  check(cublasDestroy(p.handle));
} catch (const std::exception &e) {
  std::fprintf(stderr, "Invalid benchmark argument: %s\n", e.what());
  return 2;
}
