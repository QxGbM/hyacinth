#pragma once
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/rank_k.h>

namespace hyacin::intblas {
using namespace cutlass::gemm;
template <int R, int C, int K, int WR, int WC>
using Rank =
    device::RankK<int8_t, cutlass::layout::RowMajor, int32_t, cutlass::layout::ColumnMajor,
                  cutlass::FillMode::kUpper, int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                  GemmShape<R, C, K>, GemmShape<WR, WC, K>, GemmShape<16, 8, 32>,
                  cutlass::epilogue::thread::LinearCombination<int32_t, 1, int32_t, int32_t>,
                  threadblock::GemmIdentityThreadblockSwizzle<>, 3, 16, true, cutlass::arch::OpMultiplyAddSaturate>;

// Keep RankK's whole-CTA triangle test. IntBLAS permits output below the
// diagonal, so use the ordinary bounded stores even in diagonal CTAs.
template <class Epilogue>
struct FullTileEpilogue : Epilogue {
  using Epilogue::Epilogue;
  using Iterator = typename Epilogue::OutputTileIterator;
  struct OutputTileIterator : Iterator {
    CUTLASS_DEVICE
    OutputTileIterator(typename Iterator::Params const &params, typename Iterator::Element *ptr,
                       cutlass::MatrixCoord extent, int thread, cutlass::MatrixCoord offset, cutlass::FillMode)
        : Iterator(params, ptr, extent, thread, offset, cutlass::FillMode::kNone) {}
  };
  // Select the base epilogue overload for two iterators, rather than a source functor.
  template <class Accumulators>
  CUTLASS_DEVICE void operator()(typename Epilogue::OutputOp const &op, Iterator dst,
                                 Accumulators const &acc, Iterator src) {
    Epilogue::operator()(op, dst, acc, src);
  }
};

template <class Kernel>
using FullTileRankK = cutlass::gemm::kernel::RankKUniversal<
    typename Kernel::Mma, FullTileEpilogue<typename Kernel::Epilogue>,
    typename Kernel::ThreadblockSwizzle, Kernel::kFillModeC>;
} // namespace hyacin::intblas
