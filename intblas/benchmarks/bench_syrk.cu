#include "internal.hpp"
#include "full_rank.cuh"
#include "syrk_plan.hpp"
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

static void check(cutlass::Status s) {
  if (s != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "%s\n", cutlassGetStatusString(s));
    std::exit(2);
  }
}

using hyacin::intblas::Rank;
using cutlass::gemm::GemmUniversalMode;

struct Method {
  const char *name;
  std::function<void()> run;
  int64_t products; // output dot products per batch, including redundant work
  std::vector<float> times;
};

// In CUTLASS 4.9 RankK requires SplitKSerial=true for batch_count > 1.
// kBatched selects independent batch offsets, each processing the entire K.
template <class Op> void prepare(Op &op, const Problem &p, void *&workspace) {
  typename Op::Arguments args(GemmUniversalMode::kBatched, {p.n, p.n, p.m}, p.batches, {1, 0}, p.a, p.out, p.out,
                              p.sa, p.sc, p.sc, p.m, p.n, p.n);
  check(Op::can_implement(args));
  auto bytes = Op::get_workspace_size(args);
  if (bytes)
    check(cudaMalloc(&workspace, bytes));
  check(op.initialize(args, workspace));
}

int main(int argc, char **argv) try {
  const int m = argc > 1 ? std::stoi(argv[1]) : 65536;
  const int n = argc > 2 ? std::stoi(argv[2]) : 2048;
  const int batches = argc > 3 ? std::stoi(argv[3]) : 4;
  const int rounds = argc > 4 ? std::stoi(argv[4]) : 24;
  const int tile = argc == 7 ? std::stoi(argv[5]) : 0;
  const int splits = argc == 7 ? std::stoi(argv[6]) : 1;
  if ((argc > 5 && argc != 7) || (argc == 7 && tile != 64 && tile != 128) ||
      splits < 1 || splits > m / 64 || batches > 65535 / splits || m <= 0 || m % 128 || m > 130944 || n <= 0 || n % 128 || n > 32768 || batches < 1 ||
      batches > 65535 || rounds < 1 || rounds > 1000) {
    std::fprintf(stderr, "usage: bench_syrk [M (128-aligned <=130944) N (128-aligned <=32768) batches rounds [tile(64|128) splits]]\n");
    return 2;
  }
  const int64_t sa = int64_t(m) * n, sc = int64_t(n) * n;
  Problem p{m, n, batches, sa, sc};
  cudaDeviceProp gpu{};
  check(cudaGetDeviceProperties(&gpu, 0));
  std::printf("%s M=%d N=%d batches=%d rounds=%d\n", gpu.name, m, n, batches, rounds);
  check(cublasCreate(&p.handle));
  hyacin_intblas_handle_t h{};
  check(hyacin_intblas_init(&h, p.handle));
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

  Rank<128, 64, 128, 64, 32> small;
  Rank<256, 128, 64, 64, 64> large;
  Rank<128, 128, 64, 64, 64> square;
  void *scratch[3]{};
  prepare(small, p, scratch[0]);
  prepare(large, p, scratch[1]);
  prepare(square, p, scratch[2]);
  // Column-major RankK uses a transposed lower-triangle mainloop.
  // Each active CTA computes a full tile, even at a padded row boundary.
  auto rank_products = [n](int rows, int cols) {
    int64_t count = 0;
    for (int row = 0; row < n; row += rows)
      for (int col = 0; col < n && col < row + rows; col += cols)
        count += int64_t(rows) * cols;
    return count;
  };
  auto diagonal = [n](int width) { return int64_t(n) * (n + width) / 2; };
  // cuBLAS panel dimensions are known, its internal MMA padding is opaque.
  int64_t blocked = 0;
  for (int end = n; end > 0; end -= 512)
    blocked += int64_t(end) * std::min(end, 512);
  const int auto_tile = hyacin::intblas::syrk_plan(n, m, batches, h.sm_count).tile;
  std::vector<Method> methods{{"cuBLAS-512", [&] { p.blocked(); }, blocked},
                              {"RankK-128x64x128", [&] { check(small.run()); }, rank_products(128, 64)},
                              {"RankK-256x128x64", [&] { check(large.run()); }, rank_products(256, 128)},
                              {"RankK-128x128x64", [&] { check(square.run()); }, rank_products(128, 128)},
                              {"IntBLAS-auto", [&] {
                                 check(hyacin_intblas_i8_i32_upper_syrk(&h, n, m, p.a, m, sa, p.out, n, sc, batches));
                               }, diagonal(auto_tile)}};
  if (tile) {
    std::printf("Forced tile=%d splits=%d\n", tile, splits);
    methods.push_back({"CuTe-forced", [&] {
      check(hyacin::intblas::split_syrk(&h, n, m, p.a, m, sa, p.out, n, sc, batches, tile, splits));
    }, diagonal(tile)});
  }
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
  for (auto ptr : scratch)
    check(cudaFree(ptr));
  check(cudaFree(p.a));
  check(cudaFree(p.ref));
  check(cudaFree(p.out));
  check(cublasDestroy(p.handle));
} catch (const std::exception &e) {
  std::fprintf(stderr, "Invalid benchmark argument: %s\n", e.what());
  return 2;
}
