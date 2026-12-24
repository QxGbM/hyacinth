
#include <hyacin.h>
#include <hyacin_intblas.h>
#include "internal.hpp"
#include "crt_constants.hpp"
#include <iterator>
#include <limits>
#include <tuple>
#include <vector>
#include <algorithm>
#include <cstdio>

constexpr int32_t alignmentN = 127, alignmentK = 127;

// Return the quantization order, upper u for the batch scan, and rows per product.
static inline std::tuple<int32_t, int32_t, int32_t> gram_algorithm(
    char& alg, int32_t K, int32_t u, int32_t Complex, int32_t segmentK, double batch_penalty) {
  constexpr int32_t limbs_u_list[]{7, 14, 22, 30, 38, 46, 54, 62, 70, 78, 86, 94};
  u = std::max(0, u);
  K = (std::max(1, K) + alignmentK) & ~alignmentK;
  // Keep a user-supplied CRT target within its row budget and aligned
  // before computing the modulus order and any larger flush size.
  segmentK = segmentK > alignmentK ? (std::min(segmentK, K) & ~alignmentK) : K;

  const auto limb = std::lower_bound(std::begin(limbs_u_list), std::end(limbs_u_list), u);
  const int32_t orderA_limbs = 1 + int32_t(limb - limbs_u_list);
  const bool force_crt = alg == 'C' || alg == 'c';
  if (force_crt || (alg != 'L' && alg != 'l' && orderA_limbs > 2)) {
    const auto* range = Complex ? U8CRT2M::range : U8CRT::range;
    const auto* end = Complex ? std::end(U8CRT2M::range) : std::end(U8CRT::range);
    const int32_t crt_bits = 2 * u + 1 + int32_t(std::ceil(std::log2(double(segmentK))));
    const auto* limit = std::lower_bound(range, end, crt_bits);
    if (limit != end) {
      const int32_t orderA_crt = 1 + int32_t(limit - range);
      const double cost_limbs = batch_penalty * orderA_limbs * 0.5 + orderA_limbs * (orderA_limbs - 1) / 2
                              + (Complex ? orderA_limbs * orderA_limbs : 0);
      const double cost_crt = batch_penalty * (Complex
          ? orderA_crt + 0.5 * std::max(0, orderA_crt - U8CRT2M::len_2m_moduli)
          : orderA_crt * 0.5);
      if (force_crt || cost_crt < cost_limbs) {
        const int32_t slack = *limit - crt_bits;
        alg = 'C';
        // Each extra bit of u costs two CRT bits, while doubling K costs one.
        return {orderA_crt, u + slack / 2, int32_t(std::min<int64_t>(K, int64_t(segmentK) << slack))};
      }
    } else if (force_crt) {
      alg = 'C';
      return {0, u, 0};
    }
  }
  alg = 'L';
  return {orderA_limbs, *limb, K};
}

extern "C" void hyacinXherkBatchInit(const hyacinHandle_t* handle, double eps, uint64_t M, int32_t N, hyacinPrecision_t Atype, int32_t* uA, int32_t* cPanels, int32_t* lPanels, uint64_t* stride) {
  if (stride) { uint64_t N64 = uint64_t(std::max(0, N)); *stride = (N64 * N64 + N64) >> 1; }
  if (uA != nullptr || cPanels != nullptr || lPanels != nullptr) {
    constexpr hyacinPrecision_t real_type[]{ HYACIN_F64, HYACIN_F64, HYACIN_F32, HYACIN_F32, HYACIN_F16, HYACIN_F16, HYACIN_DD, HYACIN_DD, HYACIN_TF, HYACIN_TF, HYACIN_QF, HYACIN_QF };
    constexpr int32_t type_mantissa[]{ 52, 52, 23, 23, 10, 10, 105, 105, 71, 71, 95, 95 };
    constexpr int32_t u_practical_limit = 80; // u <= 80 to satisfy implementation assumptions

    if (uint64_t(1) < M) { --M; M |= M >> 1; M |= M >> 2; M |= M >> 4; M |= M >> 8; M |= M >> 16; M |= M >> 32; ++M; } else { M = uint64_t(1); }
    int32_t exp_eps; double frac = std::frexp(std::abs(eps), &exp_eps);
    int32_t u = std::clamp(int32_t(frac == 0.5) - exp_eps, 0, type_mantissa[int32_t(Atype)]);
    int32_t Complex = int32_t(Atype != real_type[int32_t(Atype)]), u_corr = std::max(-1, std::min(u_practical_limit, handle->QuantizeBitCorrection + u));
    if (uA) { *uA = u_corr; } if (cPanels) { *cPanels = 1 + Complex; }
    if (lPanels) { *lPanels = (0 <= u_corr) ? ((63 + std::max(0, (u_corr + Complex) * 2) + int32_t(std::ceil(std::log2(double(M))))) / 63) : 0; assert(*lPanels <= 3); }
  }
}

namespace {

// The worst signed INT8 product is (-128) * (-128). Both limb and CRT
// kernels consume each INT32 dot product before starting the next segment.
template <class Process>
static inline void for_each_k_segment(int32_t K, int32_t beta, Process process) {
  constexpr int32_t maxK = (std::numeric_limits<int32_t>::max() / (128 * 128)) & ~alignmentK;
  constexpr int32_t halfK = 65536;
  for (int32_t offset = 0; offset < K;) {
    const int32_t remaining = K - offset;
    int32_t length = remaining;
    if (remaining > maxK) {
      // Avoid leaving a short tail. K and both split sizes are 128-aligned.
      length = remaining - maxK < halfK ? halfK : maxK;
    }
    process(offset, length, offset == 0 ? beta : 1);
    offset += length;
  }
}

enum class Product { Upper, Cross };

// N is the logical panel width. Products write a padded square scratch tile.
// Only the row offset and reduction length change between K segments.
struct GramBatch {
  const hyacin_intblas_handle_t& handle;
  int32_t N, paddedN, K;
  int32_t* scratch;

  int64_t panel_stride() const { return int64_t(N) * K; }
  int64_t scratch_stride() const { return int64_t(paddedN) * paddedN; }

  template <Product product, int32_t panels>
  inline void multiply(const int8_t* A, int32_t batches, int32_t length) const {
    const int64_t stride = panel_stride() * panels;
    if constexpr (product == Product::Upper) {
      CUBLAS_CHECK(hyacin_intblas_i8_i32_upper_syrk(&handle, paddedN, length, A, K, stride,
                                                    scratch, paddedN, scratch_stride(), batches));
    } else {
      CUBLAS_CHECK(hyacin_intblas_i8_i32_gemm(&handle, paddedN, paddedN, length,
                                              A, K, stride, A + panel_stride(), K, stride,
                                              scratch, paddedN, scratch_stride(), batches));
    }
  }
};

template <class Accumulate>
static inline void limb_cross(cudaStream_t stream, const GramBatch& gram, const int8_t* left, const int8_t* right,
                              int32_t shift, int32_t count, int32_t beta, int32_t orderC, uint64_t* C, Accumulate accumulate) {
  const int32_t width = (gram.N * count + alignmentN) & ~alignmentN;
  for_each_k_segment(gram.K, beta, [&](int32_t offset, int32_t length, int32_t add) {
    CUBLAS_CHECK(hyacin_intblas_i8_i32_gemm(&gram.handle, gram.paddedN, width, length,
                                            left + offset, gram.K, 0, right + offset, gram.K, 0,
                                            gram.scratch, gram.paddedN, 0, 1));
    accumulate(stream, add, gram.N, shift, count, gram.scratch, gram.paddedN, orderC, C);
  });
}

template <int32_t Complex>
static inline void i8herk_limbs(cudaStream_t stream, cudaMemPool_t mempool, const hyacin_intblas_handle_t& handle,
                                int32_t M, int32_t N, int32_t orderA, int8_t* A, int32_t algnM,
                                int32_t beta, int32_t orderC, uint64_t* C, FILE* logger) {
  const int32_t algnN = (N + alignmentN) & ~alignmentN;
  GramBatch gram{handle, N, algnN, algnM, nullptr};
  CUDA_CHECK(cudaMallocFromPoolAsync((void**)&gram.scratch, gram.scratch_stride() * orderA * sizeof(int32_t), mempool, stream));
  if (M < algnM) {
    const int64_t columns = int64_t(N) * orderA * (Complex ? 3 : 1);
    CUDA_CHECK(cudaMemset2DAsync(A + M, algnM, 0, algnM - M, columns, stream));
  }

  for_each_k_segment(algnM, beta, [&](int32_t offset, int32_t length, int32_t add) {
    gram.multiply<Product::Upper, 1>(A + offset, orderA, length);
    internal::int8::accumulate_limbs_diag(stream, add, N, orderA, gram.scratch, algnN, gram.scratch_stride(), orderC, C);
  });

  // Each real limb pairs with its predecessors. Imaginary products pair
  // every limb of the second panel group with the entire third group.
  const int64_t stride = gram.panel_stride();
  for (int32_t i = 1; i < orderA; ++i) {
    limb_cross(stream, gram, A + i * stride, A, i * 8, i, 1, orderC, C, internal::int8::accumulate_limbs_cross_real);
  }
  if constexpr (Complex) {
    const int8_t* second = A + orderA * stride;
    const int8_t* third = second + orderA * stride;
    for (int32_t i = 0; i < orderA; ++i) {
      limb_cross(stream, gram, second + i * stride, third, i * 8, orderA, i == 0 ? beta : 1,
                 orderC, C, internal::int8::accumulate_limbs_cross_imag);
    }
  }
  CUDA_CHECK(cudaFreeAsync(gram.scratch, stream));
  if (logger) std::fprintf(logger, "I8I32-GEMM-%s [algo=TN,limbs] [M=N=%d] [K=%d] [Order=%d]\n",
                           Complex ? "COMPLEX" : "REAL", algnN, algnM, orderA);
}

// Each residue group starts from zero. The caller's beta applies only
// when reconstructing the packed Gram matrix from the completed residues.
template <Product product, int32_t panels, class Accumulate>
static inline void crt_residues(cudaStream_t stream, const GramBatch& gram, const int8_t* input,
                                int32_t count, int32_t orderA, uint32_t* B, Accumulate accumulate) {
  for_each_k_segment(gram.K, 0, [&](int32_t offset, int32_t length, int32_t add) {
    gram.multiply<product, panels>(input + offset, count, length);
    accumulate(stream, add, gram.N, orderA, gram.scratch, gram.paddedN, gram.scratch_stride(), B);
  });
}

template <int32_t Complex>
static inline void i8herk_crt(cudaStream_t stream, cudaMemPool_t mempool, const hyacin_intblas_handle_t& handle,
                              int32_t M, int32_t N, int32_t orderA, int8_t* A, int32_t algnM,
                              int32_t beta, int32_t orderC, uint64_t* C, FILE* logger) {
  const int32_t algnN = (N + alignmentN) & ~alignmentN;
  const int32_t paired = std::min(orderA, U8CRT2M::len_2m_moduli);
  const int32_t extra = orderA - paired;
  const int32_t scratchCount = Complex ? std::max(orderA, U8CRT2M::len_2m_moduli) : orderA;
  const int64_t packed = int64_t(N) * (int64_t(N) + 1) / 2;
  GramBatch gram{handle, N, algnN, algnM, nullptr};
  uint32_t* B = nullptr;
  CUDA_CHECK(cudaMallocFromPoolAsync((void**)&gram.scratch, gram.scratch_stride() * scratchCount * sizeof(int32_t), mempool, stream));
  CUDA_CHECK(cudaMallocFromPoolAsync((void**)&B, packed * ((orderA + 3) / 4) * (Complex ? sizeof(uint64_t) : sizeof(uint32_t)), mempool, stream));
  if (M < algnM) {
    const int64_t columns = int64_t(N) * (Complex ? 2 * orderA + extra : orderA);
    CUDA_CHECK(cudaMemset2DAsync(A + M, algnM, 0, algnM - M, columns, stream));
  }

  if constexpr (Complex) {
    crt_residues<Product::Cross, 2>(stream, gram, A, paired, orderA, B, internal::int8::accumulate_crt_rotate);
    if (extra > 0) {
      const int8_t* triples = A + 2 * paired * gram.panel_stride();
      crt_residues<Product::Upper, 3>(stream, gram, triples, extra, orderA, B,
                                      internal::int8::accumulate_crt_extra_real);
      crt_residues<Product::Cross, 3>(stream, gram, triples + gram.panel_stride(), extra, orderA, B,
                                      internal::int8::accumulate_crt_extra_imag);
    }
  } else {
    crt_residues<Product::Upper, 1>(stream, gram, A, orderA, orderA, B, internal::int8::accumulate_crt_diag_real);
  }
  CUDA_CHECK(cudaFreeAsync(gram.scratch, stream));
  if constexpr (Complex) {
    internal::int8::reconstruct_complex(stream, beta, packed, orderA, B, orderC, C);
  } else {
    internal::int8::reconstruct_real(stream, beta, packed, orderA, B, orderC, C);
  }
  CUDA_CHECK(cudaFreeAsync(B, stream));
  if (logger) std::fprintf(logger, "I8I32-GEMM-%s [algo=TN,crt] [M=N=%d] [K=%d] [Order=%d]\n",
                           Complex ? "COMPLEX" : "REAL", algnN, algnM, orderA);
}

} // namespace

template <class matrix_t> static inline void herk_dispatcher(const hyacinHandle_t* handle, int32_t M, int32_t N, const matrix_t* A, int32_t lda, int32_t u, const int32_t* vexp, int32_t beta, int32_t orderC, uint64_t* C) {
  constexpr int32_t Complex = int32_t(std::is_same_v<matrix_t, cuDoubleComplex> || std::is_same_v<matrix_t, cuComplex> || std::is_same_v<matrix_t, __half2>);
  constexpr uint64_t elem = uint64_t(Complex ? sizeof(uint64_t) : sizeof(uint32_t));
  cudaStream_t stream = handle->cudaStream; cudaMemPool_t mempool = handle->mempool;
  if ((M <= 0 || u < 0) && beta == 0) { CUDA_CHECK(cudaMemsetAsync(C, 0, uint64_t(N) * uint64_t(N + 1) * uint64_t(orderC) * elem, stream)); return; }

  hyacin_intblas_handle_t intblas{};
  CUBLAS_CHECK(hyacin_intblas_init(&intblas, handle->cublasHandle));
  char alg = handle->GramMatrixAlgorithm;
  const auto [orderA, scan_u, algnM] = gram_algorithm(alg, M, u + Complex, Complex, handle->TCGemmTargetK, handle->StrideBatchPerfPenalty);
  const int32_t algnN = (N + alignmentN) & ~alignmentN;
  if (alg == 'L') {
    uint64_t strideA = uint64_t(algnM) * uint64_t(N) * uint64_t(orderA), a_len = uint64_t(algnM) * uint64_t(algnN - N);
    if constexpr(Complex) { a_len += strideA * uint64_t(3); } else { a_len += strideA; }
    int8_t* W = nullptr; CUDA_CHECK(cudaMallocFromPoolAsync((void**)&W, a_len, mempool, stream));
    internal::int8::quantize_limbs(stream, M, N, orderA, A, lda, vexp, W, algnM);
    i8herk_limbs<Complex>(stream, mempool, intblas, M, N, orderA, W, algnM, beta, orderC, C, (FILE*)handle->logger);
    CUDA_CHECK(cudaFreeAsync(W, stream));
  } else {
    uint64_t strideA = uint64_t(algnM) * uint64_t(N), a_len = uint64_t(algnM) * uint64_t(algnN - N);
    if constexpr(Complex) { a_len += strideA * uint64_t(orderA * 2 + std::max(orderA - U8CRT2M::len_2m_moduli, 0)); } else { a_len += strideA * uint64_t(orderA); }
    int8_t* W = nullptr; CUDA_CHECK(cudaMallocFromPoolAsync((void**)&W, a_len, mempool, stream));
    for (int32_t y = 0; y < M; y += algnM) {
      int32_t rows = std::min(M - y, algnM);
      internal::int8::quantize_crt(stream, rows, N, orderA, &A[y], lda, vexp, W, algnM);
      i8herk_crt<Complex>(stream, mempool, intblas, rows, N, orderA, W, algnM, beta, orderC, C, (FILE*)handle->logger); beta = 1;
    }
    CUDA_CHECK(cudaFreeAsync(W, stream));
  }
}

template <class matrix_t> static inline void herk_batch_dispatcher(const hyacinHandle_t* handle, int32_t batches, int32_t segM, int32_t lastM, int32_t N, const matrix_t* A, int32_t lda, int32_t u, const int32_t* vexp, int32_t beta, int32_t orderC, uint64_t* C) {
  constexpr int32_t Complex = int32_t(std::is_same_v<matrix_t, cuDoubleComplex> || std::is_same_v<matrix_t, cuComplex> || std::is_same_v<matrix_t, __half2>);
  cudaStream_t stream = handle->cudaStream; cudaMemPool_t mempool = handle->mempool;
  hyacin_intblas_handle_t intblas{};
  CUBLAS_CHECK(hyacin_intblas_init(&intblas, handle->cublasHandle));
  int32_t* segU = nullptr; CUDA_CHECK(cudaMallocFromPoolAsync((void**)&segU, uint64_t(sizeof(int32_t)) * uint64_t(batches), mempool, stream));
  internal::int8::vector_range(stream, batches, N, u + Complex, vexp, segU); 

  int32_t u_floor = Complex, u_ceil = Complex + u, M = (batches - 1) * segM + lastM; std::vector<std::pair<int32_t, int32_t>> limb_batches;
  while (u_floor <= u_ceil) {
    char algo = handle->GramMatrixAlgorithm;
    const auto [order, scan_u, rows] = gram_algorithm(algo, M, u_floor, Complex, handle->TCGemmTargetK, handle->StrideBatchPerfPenalty);
    // A later limb order can become competitive again after a CRT choice.
    // Segments in a skipped range join the next limb group that fits.
    if (algo == 'L') limb_batches.emplace_back(order, scan_u);
    u_floor = scan_u + 1;
  }
  std::vector<int32_t> segmentsU(batches);
  CUDA_CHECK(cudaMemcpyAsync(&segmentsU[0], segU, uint64_t(batches) * uint64_t(sizeof(int32_t)), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaFreeAsync(segU, stream));

  std::vector<int32_t> batchRows(int32_t(limb_batches.size()) + 1, 0);
  for (int32_t i = 0; i < batches; ++i) {
    int32_t uc = segmentsU[i]; if (0 <= uc) {
      int32_t idx = std::distance(limb_batches.begin(), std::find_if(limb_batches.begin(), limb_batches.end(), [=](const std::pair<int32_t, int32_t>& t) { return uc <= t.second; }));
      batchRows[idx] += (i + 1 == batches) ? lastM : segM; segmentsU[i] = idx;
    } else { segmentsU[i] = -1; }
  }

  int32_t ceil_batch_rows = batchRows.back();
  char algo = handle->GramMatrixAlgorithm;
  auto [ceil_order, ceil_u, ceil_rows] = gram_algorithm(algo, ceil_batch_rows, u_ceil, Complex,
                                                       handle->TCGemmTargetK, handle->StrideBatchPerfPenalty);
  if (algo == 'L') { limb_batches.emplace_back(ceil_order, ceil_u); }

  // Pool small groups upward, stopping at the last populated group even
  // when it is undersized. Empty orders must not create extra products.
  const int32_t min_batch_rows = handle->TCGemmTargetK;
  if (min_batch_rows > alignmentK) {
    int32_t last = int32_t(batchRows.size()) - 1;
    while (last > 0 && batchRows[last] == 0) --last;
    std::vector<int32_t> destination(batchRows.size());
    int32_t first = 0, pending = 0;
    for (int32_t b = 0; b <= last; ++b) {
      if (batchRows[b] > 0) {
        pending += batchRows[b];
        batchRows[b] = 0;
        if (pending >= min_batch_rows || b == last) {
          std::fill(destination.begin() + first, destination.begin() + b + 1, b);
          batchRows[b] = pending;
          first = b + 1;
          pending = 0;
        }
      }
    }
    for (auto& group : segmentsU) {
      if (group >= 0) group = destination[group];
    }
    // Recompute the CRT order and flush size if pooling added limb rows.
    if (algo == 'C' && batchRows.back() > ceil_batch_rows) {
      ceil_batch_rows = batchRows.back();
      std::tie(ceil_order, ceil_u, ceil_rows) = gram_algorithm(algo, ceil_batch_rows, u_ceil, Complex,
                                                             handle->TCGemmTargetK, handle->StrideBatchPerfPenalty);
    }
  }

  int32_t algnN = (N + alignmentN) & (~alignmentN), n_limb_batches = int32_t(limb_batches.size());
  for (int32_t b = 0; b < n_limb_batches; ++b) if (0 < batchRows[b]) {
    int32_t orderA = limb_batches[b].first, algnM = (batchRows[b] + alignmentK) & (~alignmentK);
    uint64_t strideA = uint64_t(algnM) * uint64_t(N) * uint64_t(orderA), a_len = uint64_t(algnM) * uint64_t(algnN - N);
    if constexpr(Complex) { a_len += strideA * uint64_t(3); } else { a_len += strideA; }
    int8_t* W = nullptr; CUDA_CHECK(cudaMallocFromPoolAsync((void**)&W, a_len, mempool, stream));
    int32_t rowsW = 0, i = 0;
    while (i < batches && segmentsU[i] != b) { ++i; }
    while (i < batches) {
      int32_t i_end = i; while (i_end < batches && segmentsU[i_end] == b) { ++i_end; }
      int32_t rowsA = i * segM, rows = std::min(M, i_end * segM) - rowsA;
      internal::int8::quantize_limbs(stream, rows, N, orderA, &A[rowsA], lda, vexp, &W[rowsW], algnM);
      rowsW += rows; i = i_end; while (i < batches && segmentsU[i] != b) { ++i; }
    }
    i8herk_limbs<Complex>(stream, mempool, intblas, rowsW, N, orderA, W, algnM, beta, orderC, C, (FILE*)handle->logger); beta = 1;
    CUDA_CHECK(cudaFreeAsync(W, stream));
  }

  if (algo == 'C' && 0 < ceil_batch_rows) {
    int32_t orderA = ceil_order, algnM = ceil_rows; std::div_t flushes = std::div(ceil_batch_rows, algnM);
    int32_t crtLastM = 0 < flushes.rem ? ((flushes.rem + alignmentK) & (~alignmentK)) : algnM, flushes_count = flushes.quot - int32_t(flushes.rem == 0);
    uint64_t strideA = uint64_t(algnM) * uint64_t(N), a_len = uint64_t(algnM) * uint64_t(algnN - N);
    if constexpr(Complex) { a_len += strideA * uint64_t(orderA * 2 + std::max(orderA - U8CRT2M::len_2m_moduli, 0)); } else { a_len += strideA * uint64_t(orderA); }
    int8_t* W = nullptr; CUDA_CHECK(cudaMallocFromPoolAsync((void**)&W, a_len, mempool, stream));
    int32_t rowsW = 0, i = 0; 
    while (i < batches && segmentsU[i] != n_limb_batches) { ++i; }
    while (i < batches) {
      int32_t i_end = i; while (i_end < batches && segmentsU[i_end] == n_limb_batches) { ++i_end; }
      int32_t rowsA = i * segM, rows = std::min(M, i_end * segM) - rowsA;
      if (algnM < (rowsW + rows)) {
        int32_t seg1 = algnM - rowsW, seg2 = rows - seg1;
        if (0 < seg1) { internal::int8::quantize_crt(stream, seg1, N, orderA, &A[rowsA], lda, vexp, &W[rowsW], algnM); }
        i8herk_crt<Complex>(stream, mempool, intblas, algnM, N, orderA, W, algnM, beta, orderC, C, (FILE*)handle->logger); beta = 1; --flushes_count;
        while (algnM < seg2) {
          internal::int8::quantize_crt(stream, algnM, N, orderA, &A[rowsA + seg1], lda, vexp, W, algnM);
          i8herk_crt<Complex>(stream, mempool, intblas, algnM, N, orderA, W, algnM, beta, orderC, C, (FILE*)handle->logger); beta = 1; --flushes_count;
          seg1 += algnM; seg2 -= algnM;
        }
        if (0 < seg2) { internal::int8::quantize_crt(stream, seg2, N, orderA, &A[rowsA + seg1], lda, vexp, W, flushes_count ? algnM : crtLastM); } rowsW = seg2;
      } else { internal::int8::quantize_crt(stream, rows, N, orderA, &A[rowsA], lda, vexp, &W[rowsW], flushes_count ? algnM : crtLastM); rowsW += rows; }
      i = i_end; while (i < batches && segmentsU[i] != n_limb_batches) { ++i; }
    }
    if (0 < rowsW) { i8herk_crt<Complex>(stream, mempool, intblas, rowsW, N, orderA, W, flushes_count ? algnM : crtLastM, beta, orderC, C, (FILE*)handle->logger); beta = 1; }
    CUDA_CHECK(cudaFreeAsync(W, stream));
  }
}

extern "C" void hyacinXherkBatch(const hyacinHandle_t* handle, int32_t batches, int32_t segM, int32_t lastM, int32_t N, hyacinPrecision_t Atype, const void* A, int32_t lda, int32_t u, const int32_t* vexp, int32_t beta, int32_t orderC, uint64_t* C) {
  if (N <= 0 || orderC <= 0) { return; }
  internal::timer::register_distribute_kernel(handle->cudaStream, handle->timer);
  
  if (batches <= 1) switch (Atype) {
    case HYACIN_F64: herk_dispatcher(handle, lastM, N, (const double*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F32: herk_dispatcher(handle, lastM, N, (const float*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F16: herk_dispatcher(handle, lastM, N, (const __half*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F64_COMPLEX: herk_dispatcher(handle, lastM, N, (const cuDoubleComplex*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F32_COMPLEX: herk_dispatcher(handle, lastM, N, (const cuComplex*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F16_COMPLEX: herk_dispatcher(handle, lastM, N, (const __half2*)A, lda, u, vexp, beta, orderC, C); return;
    default: return;
  } else switch (Atype) {
    case HYACIN_F64: herk_batch_dispatcher(handle, batches, segM, lastM, N, (const double*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F32: herk_batch_dispatcher(handle, batches, segM, lastM, N, (const float*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F16: herk_batch_dispatcher(handle, batches, segM, lastM, N, (const __half*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F64_COMPLEX: herk_batch_dispatcher(handle, batches, segM, lastM, N, (const cuDoubleComplex*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F32_COMPLEX: herk_batch_dispatcher(handle, batches, segM, lastM, N, (const cuComplex*)A, lda, u, vexp, beta, orderC, C); return;
    case HYACIN_F16_COMPLEX: herk_batch_dispatcher(handle, batches, segM, lastM, N, (const __half2*)A, lda, u, vexp, beta, orderC, C); return;
    default: return;
  }
}
