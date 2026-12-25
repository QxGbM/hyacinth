#pragma once
#include "i8_plan.hpp"

namespace hyacin::intblas {
// Logical pointer GEMM tiles. A tile can occupy several physical CTAs.
struct PointerPlan {
  int m, n, tiles, b1, k1, b2, k2;
  bool split() const { return b1 > 1 || b2 > 0; }
};

// A square of side max(m,n) contains max(m,n)/min(m,n) rectangular tiles.
// Keep every rectangle intersecting the upper triangle, including the diagonal.
inline int64_t pointer_tiles(int width, int m, int n) {
  const int side = std::max(m, n);
  const int64_t groups = width / side;
  return groups * (groups + 1) / 2 * (side / std::min(m, n));
}

// Each group of max(m,n) rows has the same first active column. Locate
// the group by prefix count, then enumerate columns fastest within a row.
__host__ __device__ inline void tile_origin(PointerPlan p, int width, int tile, int &row, int &col) {
  const int side = (p.m > p.n ? p.m : p.n), groups = width / side, ratio = side / (p.m < p.n ? p.m : p.n);
  int lo = 0, hi = groups;
  while (hi - lo > 1) {
    int mid = (hi + lo) / 2;
    int64_t prefix = int64_t(mid) * (2 * groups - mid + 1) / 2 * ratio;
    if (prefix <= tile)
      lo = mid;
    else
      hi = mid;
  }
  const int base = lo * side, columns = (width - base) / p.n;
  const int local = tile - int(int64_t(lo) * (2 * groups - lo + 1) / 2 * ratio);
  row = base + (local / columns) * p.m;
  col = base + (local % columns) * p.n;
}

// Each 256 square typically covers two or more physical CTAs on SM86.
// Favor complete waves, and prefer a single GEMM over two unequal groups.
inline int pointer_parts(int jobs, int k, int sms, bool large) {
  const int units = k / 256;
  const int limit = std::min(32, k / (large ? 4096 : 2048));
  if (limit < 2 || jobs >= 4LL * sms)
    return 1;
  const int target = large && k >= 49152 ? 4 : 2;
  int choice = 1;
  double best = 0;
  for (int s = 1; s <= limit; ++s) {
    // Bound automatic split workspace to 128 MiB on 64 SMs (256-square tiles).
    if (s > 1 && int64_t(jobs) * s > 8LL * sms)
      break;
    const int extra = units % s;
    const int first = std::max(extra, s - extra);
    const int second = s - first;
    // Count idle slots at the end of each call independently.
    const int64_t active = int64_t(jobs) * s;
    const int64_t waves = (int64_t(jobs) * first + sms - 1) / sms + (int64_t(jobs) * second + sms - 1) / sms;
    const double fill = double(active) / (waves * sms);
    const double load = double(active) / sms;
    const double coverage = std::min(1., load / target);
    // Empirical penalties for a second launch and each additional slice.
    const double cost = 1. + (second ? .16 : 0.) + .025 * (s - 1);
    const double score = (0.55 + .45 * fill) * (0.64 + .36 * coverage) / cost;
    if (score > best) {
      best = score;
      choice = s;
    }
  }
  return choice;
}

inline PointerPlan pointer_plan(int width, int k, int panels, int sms, int m = 0, int n = 0, int parts = 0) {
  if (width <= 0 || width % 256 || k <= 0 || k % 256 || k > 130816 || panels <= 0 || sms <= 0)
    return {};
  if (!m && !n) {
    const int64_t squares = pointer_tiles(width, 256, 256);
    if (squares > INT32_MAX / panels)
      return {};
    const int jobs256 = int(squares) * panels;
    const bool large = width >= 512 && k >= 24576 && jobs256 >= (sms + 7) / 8;
    m = large ? 256 : 128;
    n = m;
    if (large && jobs256 <= sms && 8LL * jobs256 >= 7LL * sms) {
      n = 128;
      if (!parts)
        parts = 1;
    }
  }
  auto valid = [](int v) { return v == 64 || v == 128 || v == 256; };
  if (!valid(m) || !valid(n))
    return {};
  const int64_t tiles = pointer_tiles(width, m, n);
  if (tiles > INT32_MAX / panels)
    return {};
  const int jobs = int(tiles) * panels;
  const int units = k / 256;
  if (!parts)
    parts = pointer_parts(jobs, k, sms, m == 256);
  if (parts < 1 || parts > units || parts > INT32_MAX / jobs)
    return {};
  const int short_k = (units / parts) * 256, longer = units % parts;
  PointerPlan p{m, n, int(tiles), parts - longer, short_k, longer, longer ? short_k + 256 : 0};
  if (p.b2 > p.b1) {
    std::swap(p.b1, p.b2);
    std::swap(p.k1, p.k2);
  }
  return p;
}

struct Int8PointerPlan {
  PointerPlan outer;
  int inner_splits = 0; // Requested CuTe splits, zero for automatic GEMM or Lt.
  bool use_lt = false;
};

inline Int8PointerPlan int8_pointer_plan(const hyacin_intblas_handle_t &h, int width, int k, int panels,
                                         int m = 0, int n = 0, int parts = 0) {
  const bool full_k = h.sm_version >= 100 && !m && !n && !parts;
  // Do not score outer partitions on SM100+. A positive inner split
  // request below still selects CuTe on every SM.
  const int side = width < 1536 ? 128 : 256;
  const auto base = full_k ? pointer_plan(width, k, panels, h.sm_count, side, side, 1)
                           : pointer_plan(width, k, panels, h.sm_count, m, n, parts);
  if (!base.tiles || m || n || parts)
    return {base};
  const int sms = h.sm_count;
  const int64_t tiles = pointer_tiles(width, 128, 128);
  if (tiles > 65535 / panels)
    return {base, 0, full_k};
  const int jobs = int(tiles) * panels;
  // At long K delegate the batch to Lt, with outer slices through SM90.
  // Keep smaller grids in GEMM when there are too few 256-square jobs.
  if ((k >= 45056 && jobs > 2 * sms) || (k >= 57344 && jobs > sms) ||
      (k >= 90112 && 2 * jobs >= sms) || (k >= 122880 && 4 * jobs >= sms)) {
    if (full_k)
      return {base, 0, true};
    // On GH200 each 256-square job can feed multiple physical CTAs.
    // Once the job count reaches three quarters of the SM count, avoid
    // the extra reduction and the narrow near-wave rectangle.
    if (h.sm_version == 90 && 4 * pointer_tiles(width, 256, 256) * panels >= 3LL * sms)
      return {pointer_plan(width, k, panels, sms, 256, 256, 1)};
    // For equal lengths, four slices already cover at least one wave
    // here. Extra slices increased reduction traffic on the A5000.
    if (base.m == 256 && base.n == 256 && base.tiles * panels * 4 >= sms &&
        k % 1024 == 0 && base.b1 + base.b2 > 4)
      return {pointer_plan(width, k, panels, sms, 256, 256, 4)};
    return {base};
  }
  const bool small = (k <= 4096 && jobs <= sms) || (k <= 8192 && 8 * jobs <= sms) ||
                     (k <= 16384 && 16 * jobs <= sms);
  const int tile = small ? 64 : 128;
  const auto direct = pointer_plan(width, k, panels, sms, tile, tile, 1);
  return {direct, inner_parts(tile, direct.tiles * panels, k, sms)};
}

cublasStatus_t pointer_syrk(const hyacin_intblas_handle_t *h, int width, int k,
                            const int8_t *a, int lda, int64_t sa, int32_t *c, int ldc, int64_t sc, int panels,
                            int tile_m = 0, int tile_n = 0, int parts = 0);

} // namespace hyacin::intblas
