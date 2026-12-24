#pragma once
#include <algorithm>
#include <cstdint>

namespace hyacin::intblas {
struct SyrkPlan {
  int tile;   // Width of each full diagonal square.
  int splits; // Zero selects direct RankK. Positive counts select CuTe.
};

inline SyrkPlan syrk_plan(int n, int k, int batches, int sms) {
  // Count active 128x128 upper-triangle CTAs across all batches.
  const int64_t side = n / 128;
  const int64_t tiles = side * (side + 1) / 2 * batches;
  if (tiles > sms) {
    // With a short second wave, split long reductions across more CTAs.
    // Reuse the square CuTe kernel instead of a second RankK specialization.
    if (2 * tiles < 3 * sms && k >= 8192)
      return {128, k < 16384 ? 2 : 4};
    return {128, 0};
  }

  const bool tiny = 12 * tiles <= sms;
  const bool use64 = n == 128 || tiny || k < 8192 ||
                     (k < 16384 && 3 * tiles <= sms) ||
                     (k <= 20480 && 6 * tiles <= sms);
  const int tile = use64 ? 64 : 128;

  // Smaller grids repay the clear and atomic updates at shorter K.
  const int split_threshold = tiny ? 2048 : (3 * tiles <= sms ? 4096 : 8192);
  if (k < split_threshold) return {tile, 1};

  const int width = n / tile;
  const int blocks = width * (width + 1) / 2 * batches;
  // Aim for two CTAs per SM on the smallest grids and on 128-wide CTAs.
  const int target = (use64 && 12 * blocks > sms ? 4 : 2) * sms;
  // Allow shorter partitions when very few output blocks are available.
  const int min_k = (16 * tiles <= sms && k <= 8192) ? 512 : 16 * tile;
  return {tile, std::max(1, std::min({32, target / blocks, k / min_k}))};
}
} // namespace hyacin::intblas
