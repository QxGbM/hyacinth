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
} // namespace hyacin::intblas
