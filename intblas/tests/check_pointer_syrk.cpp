#include "pointer_syrk.hpp"
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace hyacin::intblas;
static void check(int status, int line) {
  if (status) {
    std::fprintf(stderr, "pointer SYRK line %d: status %d\n", line, status);
    std::exit(1);
  }
}
#define CHECK(x) check((x), __LINE__)

int main() {
  for (int units = 1; units <= 511; ++units)
    for (int parts = 1; parts <= units; ++parts) {
      auto p = pointer_plan(256, units * 256, 3, 64, 128, 128, parts);
      CHECK(p.b1 < p.b2 || p.b1 + p.b2 != parts || p.k1 % 256 || p.k2 % 256 ||
            p.b1 * p.k1 + p.b2 * p.k2 != units * 256 || p.split() != (parts > 1));
    }
  CHECK(pointer_plan(256, 256, 1, 64, 128, 128, 2).tiles);
  CHECK(pointer_plan(256, 131072, 1, 64).tiles);
  // Verify the actual pointer order independently of numerical results.
  for (int m : {64, 128, 256})
    for (int n : {64, 128, 256}) {
      const int width = 1024;
      const auto plan = pointer_plan(width, 256, 1, 64, m, n, 1);
      int index = 0;
      for (int r = 0; r < width; r += m)
        for (int c = 0; c < width; c += n) {
          if (c + n <= r)
            continue;
          int row, col;
          tile_origin(plan, width, index++, row, col);
          CHECK(row != r || col != c);
        }
      CHECK(index != plan.tiles);
    }
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaMemPoolProps props{};
  props.allocType = cudaMemAllocationTypePinned;
  props.location.type = cudaMemLocationTypeDevice;
  CHECK(cudaGetDevice(&props.location.id));
  cudaMemPool_t pool;
  CHECK(cudaMemPoolCreate(&pool, &props));
  cublasHandle_t blas;
  CHECK(cublasCreate(&blas));
  CHECK(cublasSetStream(blas, stream));
  hyacin_intblas_handle_t h{};
  cublasLtHandle_t lt;
  CHECK(cublasLtCreate(&lt));
  CHECK(hyacin_intblas_init(&h, lt, stream, pool));
  hyacin_intblas_handle_t model{};
  model.sm_count = 64;
  for (int version : {80, 86, 89, 90, 100, 103, 120, 121}) {
    model.sm_version = version;
    const auto short_k = int8_pointer_plan(model, 256, 4096, 1);
    CHECK(short_k.use_lt || short_k.outer.m != 64 || short_k.outer.split() || short_k.inner_splits <= 1);
    const auto mid_k = int8_pointer_plan(model, 512, 32768, 2);
    CHECK(mid_k.use_lt || mid_k.outer.m != 128 || mid_k.outer.split() || mid_k.inner_splits != 3);
    const auto long_k = int8_pointer_plan(model, 1024, 98304, 4);
    CHECK(long_k.inner_splits || long_k.use_lt != (version >= 100));
    if (version < 100)
      CHECK(long_k.outer.m != 256 || !long_k.outer.split());
    else {
      CHECK(long_k.outer.m != 128 || long_k.outer.split() || long_k.outer.k1 != 98304);
      const auto large = int8_pointer_plan(model, 2048, 130816, 13);
      CHECK(!large.use_lt || large.outer.m != 256 || large.outer.tiles != 36 ||
            large.outer.split() || large.outer.k1 != 130816);
    }
    CHECK(int8_pointer_plan(model, 512, 32768, 2, 128, 128, 4).use_lt);
    CHECK(int8_pointer_plan(model, 512, 32768, 2, 128, 128, 4).inner_splits);
    CHECK(int8_pointer_plan(model, 512, 32768, 2, 128, 128, 4).outer.b1 != 4);
    CHECK(int8_pointer_plan(model, 256, 32768, 22000).inner_splits);
  }
  // The GH200 planner still partitions small grids but leaves a well-filled
  // 468-job batch intact. SM100 delegates both grids to Lt.
  model.sm_count = 132;
  model.sm_version = 90;
  const auto split = int8_pointer_plan(model, 1024, 98304, 4);
  CHECK(split.use_lt || split.inner_splits || split.outer.m != 256 || split.outer.b1 != 4 || split.outer.b2);
  const auto full = int8_pointer_plan(model, 2048, 130816, 13);
  CHECK(full.use_lt || full.outer.split() || full.outer.tiles != 36);
  const auto wave = int8_pointer_plan(model, 1024, 98304, 13);
  CHECK(wave.use_lt || wave.outer.split() || wave.outer.m != 256 || wave.outer.n != 256);
  const auto wide = int8_pointer_plan(model, 2048, 65536, 13);
  CHECK(wide.use_lt || wide.outer.split() || wide.outer.tiles != 36);
  CHECK(!int8_pointer_plan(model, 2048, 65536, 13, 256, 256, 2).outer.split());
  model.sm_version = 100;
  const auto delegated = int8_pointer_plan(model, 1024, 98304, 4);
  CHECK(!delegated.use_lt || delegated.outer.split() || delegated.outer.m != 128);
  model.sm_count = 64;
  model.sm_version = 121;
  for (int k = 256; k <= 130816; k += 256)
    for (int width : {256, 512, 1024, 2048})
      for (int panels : {1, 2, 4, 8, 13}) {
        const auto plan = int8_pointer_plan(model, width, k, panels);
        const auto &p = plan.outer;
        CHECK(!p.tiles || p.b1 * p.k1 + p.b2 * p.k2 != k);
        CHECK(p.split() || plan.use_lt == bool(plan.inner_splits));
        if (plan.inner_splits)
          CHECK(p.split() || p.m != p.n || p.m > 128 || plan.inner_splits > k / 64 ||
                plan.inner_splits * p.tiles * panels > 65535);
      }
  int cases = 0;
  auto run = [&](int width, int k, int panels, int spacing, int parts, bool all_tiles) {
    const int lda = k + 256, ldc = width + 256;
    const int64_t sa = int64_t(lda) * width * spacing, sc = int64_t(ldc) * width + 256;
    const size_t bytes = sa * (panels - 1) + int64_t(lda) * width;
    std::vector<int8_t> input(bytes);
    uint32_t seed = 1;
    for (auto &v : input) {
      seed = 1664525u * seed + 1013904223u;
      v = int(seed >> 24) - 128;
    }
    // Include an exact odd diagonal above 2^24, as well as the largest safe aligned dot.
    if (k > 1024) {
      std::fill_n(input.data(), k, 0);
      std::fill_n(input.data(), 1024, -128);
      input[1024] = 1;
      std::fill_n(input.data() + lda, k, -128);
    }
    int8_t *a;
    int32_t *out, *ref;
    std::vector<int32_t> expected(sc * panels), actual(sc * panels);
    const size_t output_bytes = actual.size() * sizeof(int32_t);
    CHECK(cudaMalloc((void **)&a, bytes));
    CHECK(cudaMalloc((void **)&out, output_bytes));
    CHECK(cudaMalloc((void **)&ref, output_bytes));
    CHECK(cudaMemcpyAsync(a, input.data(), bytes, cudaMemcpyHostToDevice, stream));
    const int one = 1, zero = 0;
    CHECK(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, width, k, &one, a, CUDA_R_8I, lda, sa,
                                     a, CUDA_R_8I, lda, sa, &zero, ref, CUDA_R_32I, ldc, sc, panels,
                                     CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    CHECK(cudaMemcpyAsync(expected.data(), ref, output_bytes, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    if (k > 1024)
      CHECK(expected[0] != 16777217 || expected[ldc + 1] != 16384 * k);
    auto test = [&](int tm, int tn) {
      CHECK(cudaMemsetAsync(out, 0x55, output_bytes, stream));
      if (tm < 0)
        CHECK(hyacin_intblas_i8_i32_upper_syrk(&h, width, k, a, lda, sa, out, ldc, sc, panels));
      else
        CHECK(pointer_syrk(&h, width, k, a, lda, sa, out, ldc, sc, panels, tm, tn, parts));
      CHECK(cudaMemcpyAsync(actual.data(), out, output_bytes, cudaMemcpyDeviceToHost, stream));
      CHECK(cudaStreamSynchronize(stream));
      for (int b = 0; b < panels; ++b)
        for (int64_t i = 0; i < sc; ++i) {
          int col = i / ldc, row = i % ldc;
          bool padding = col >= width || row >= width;
          if (!padding && row > col)
            continue;
          int64_t idx = b * sc + i;
          int want = padding ? 0x55555555 : expected[idx];
          if (actual[idx] != want) {
            std::fprintf(stderr, "N=%d K=%d panel=%d tile=%dx%d parts=%d (%d,%d) got %d expected %d\n", width, k,
                         b, tm, tn, parts, row, col, actual[idx], want);
            std::exit(1);
          }
        }
      ++cases;
    };
    if (all_tiles) {
      for (int m : {64, 128, 256})
        for (int n : {64, 128, 256})
          test(m, n);
    } else {
      test(0, 0);
      test(-1, 0);
    }
    CHECK(cudaFree(a));
    CHECK(cudaFree(out));
    CHECK(cudaFree(ref));
  };
  run(768, 256, 3, 2, 1, true);  // direct
  run(512, 4096, 3, 0, 4, true); // broadcast, equal lengths
  run(512, 3328, 2, 3, 5, true); // B1=3 longer, B2=2 shorter
  run(512, 2816, 2, 1, 5, true); // B1=4 shorter, B2=1 longer
  run(256, 768, 1, 1, 2, true);  // B1=B2=1
  run(256, 4096, 1, 1, 0, false);
  run(1536, 65536, 2, 0, 0, false); // broadcast at the large-tile boundary
  run(512, 33024, 2, 2, 0, false);
  run(512, 98304, 4, 1, 0, false);
  run(256, 130816, 1, 1, 0, false);
  run(256, 65536, 2, 1, 0, false);
  run(1024, 1024, 13, 1, 0, false);
  std::printf("%d exact upper-triangle and guard checks passed\n", cases);
  CHECK(cublasLtDestroy(lt));
  CHECK(cublasDestroy(blas));
  CHECK(cudaMemPoolDestroy(pool));
  CHECK(cudaStreamDestroy(stream));
}
