#pragma once
#include <algorithm>
#include <hyacin_intblas.h>

namespace hyacin::intblas {
// Each output tile maps to one CuTe GEMM CTA per inner slice.
// Favor the first full wave. Accept extra atomic updates to fill a thin tail.
inline int inner_parts(int tile, int jobs, int k, int sms) {
  if (tile == 64) {
    if (k < 2048 || jobs >= sms)
      return 1;
    return std::max(1, std::min({32, k / 512, (k <= 4096 ? sms : 2 * sms) / jobs}));
  }
  if (k < 4096 || jobs >= 5 * sms)
    return 1;
  const int limit = std::min({32, k / 1024, std::max(4, 4 * sms / jobs)});
  int choice = 1;
  double best = 0;
  for (int s = 1; s <= limit; ++s) {
    const int blocks = jobs * s;
    const int waves = (blocks + sms - 1) / sms;
    const double fill = double(blocks) / (waves * sms);
    const double cost = 1. + (s > 1 ? 600. / k : 0.) + (s - 1) * (0.009 + 230. / k);
    if (fill / cost > best) {
      best = fill / cost;
      choice = s;
    }
  }
  return choice;
}

struct SmallGemmPlan {
  int tile, splits; // Zero splits selects cuBLASLt.
};

inline SmallGemmPlan small_gemm_plan(const hyacin_intblas_handle_t &h, int m, int n, int k, int batches) {
  if (h.sm_version < 80 || k > 130944)
    return {};
  // Pointer batches can contain dimensions divisible by 64 but not 128.
  if (m % 128 || n % 128) {
    const int64_t blocks = int64_t(m / 64) * (n / 64);
    if (blocks > (k <= 8192 ? 16 : 8) / batches)
      return {};
    return {64, k <= 2048 ? 1 : k < 8192 ? 4 : 16};
  }

  const int sms = h.sm_count;
  const int64_t tiles = int64_t(m / 128) * (n / 128);
  if (tiles > sms / batches)
    return {};
  const int jobs = int(tiles) * batches;
  // With many independent panels or a long reduction, prefer cuBLASLt once
  // the 64-square grid already fills one wave.
  if (4 * jobs > sms) {
    if (m < 384 || n < 384 || k < 8192 || k > 49152)
      return {};
    return {128, inner_parts(128, jobs, k, sms)};
  }
  if (tiles < 4 && 8 * jobs > sms && k < 65536)
    return {};
  // The larger tile reuses each input twice as much but quarters the grid.
  // Many small independent panels benefit only at longer K.
  if ((jobs >= 3 && k >= 65536) ||
      (tiles >= 4 && (k >= 16384 || (8 * jobs >= sms && k >= 6144))))
    return {128, inner_parts(128, jobs, k, sms)};

  // When a single wave is full, short reductions cannot amortize a clear.
  if (k < 1536 || (4 * jobs == sms && k < 4096))
    return {64, 1};
  // Budget a second wave when the first has more than 1024 K terms
  // per 64-square CTA. Keep at least four MMA stages in every split.
  const int target = int64_t(k) * jobs > 256LL * sms ? 2 * sms : sms;
  return {64, std::max(1, std::min(k / 256, target / (4 * jobs)))};
}

// Public GEMM and SYRK use the same override. Never round a requested split
// count or fall back to cuBLASLt when the requested launch cannot run.
inline cublasStatus_t gemm_plan(const hyacin_intblas_handle_t &h, int m, int n, int k, int batches,
                                int split_k, SmallGemmPlan &plan) {
  if (!split_k) {
    plan = small_gemm_plan(h, m, n, k, batches);
    return CUBLAS_STATUS_SUCCESS;
  }
  if (split_k < 0 || split_k > k / 64)
    return CUBLAS_STATUS_INVALID_VALUE;
  const int tile = m % 128 || n % 128 ? 64 : 128;
  if (h.sm_version < 80 || k > 130944 || batches > 65535 / split_k ||
      m / tile > 65535 || (split_k > 1 && n / 4 > 65535))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  plan = {tile, split_k};
  return CUBLAS_STATUS_SUCCESS;
}
} // namespace hyacin::intblas
