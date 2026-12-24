# Contributing to Hyacin

## TSVD truncation decision

Pass the requested tolerance to the fit. [Gram quantization](src/hyacin_herk.cpp)
uses it before [TSVD rank selection](src/gram_evd.cu) divides the squared
Frobenius error budget. The SVD sums squared singular values from smallest
to largest so that small tails remain visible.

| `HYACIN_QRCP_TRUNCATE_RANK` | Pivoted Cholesky tolerance | Reduced SVD tolerance |
| --- | --- | --- |
| `1` | `eps / sqrt(2)` | `eps / sqrt(2)` |
| `0` | `0` | `eps` |

Applying the full tolerance twice can spend the same budget twice. The
[shared-energy regression](tests/hyacin_checks.cpp) uses Gram diagonal
`[10000, 81, 64]` and `eps = 0.1`. With a budget of 101.45, Cholesky could
discard 64 and the SVD could then discard 81. The combined loss of 145
exceeds the target. Splitting the budget keeps three directions here.
Disabling early truncation lets the SVD alone choose two. The split can
therefore be conservative even in exact arithmetic.

### Alternatives we tested

**Carry the residual Cholesky trace into the SVD.** We tried to subtract
the remaining Schur-complement trace from the SVD budget. At tight
tolerances, some updated diagonals were negative. In one 96 × 96 case at
`eps = 1e-14`, even their sum was negative. Independently re-summing the
stored diagonals agreed with the FP64 reduction to about `1e-16` of the
budget in the initial sweep. Higher-precision replay with identical pivots
showed errors already present in the Gram matrix and Cholesky updates.
A more expensive final sum alone would not recover the lost precision.

**Compare leading SVD energy with a double-double Gram trace.** Accumulating
both sides in double-double preserved the tiny correction in `1 - eps²`.
Conversion of the factor to FP64 and rounding in the SVD still changed the
total energy by more than the allowed loss. Taking the smaller energy as
the reference sometimes truncated too early. Taking the larger one could
make the target unreachable. Keeping the full Cholesky rank when `eps²`
was at or below FP64 machine epsilon improved accuracy but prevented further
SVD compression in that regime. For example, on the flat-tail synthetic
case, the leading-energy policy retained ten directions, the split retained
three and the optimal SVD rank was one.

### Evidence for the decision

We used the [numeric-bench](https://github.com/QxGbM/numeric-bench) generators
at revision `acfe765` for 65,536 × 2,048 matrices with a rank cap of 2,048.
The 28 cases combined complex Helmholtz wave numbers 4 and 20 and real
Gaussian length scales 0.2 and 0.5 with tolerances `1e-2, 1e-4, …, 1e-14`.
Each pair used the same input on one RTX A5000, NVHPC 26.11, FP64 storage,
GESVD, automatic Gram selection, 8,192-row segments and seven correction bits.
We alternated methods and timed five warm fits per method, excluding matrix
generation and projection checks.

| Measurement | Split budget | Leading energy with Cholesky fallback |
| --- | ---: | ---: |
| Cases with relative projection error below `eps` | 28/28 | 28/28 |
| Worst relative error divided by `eps` | 0.855 | 0.703 |
| Sum of intermediate Cholesky ranks | 10,647 | 10,456 |
| Sum of returned ranks | 9,943 | 10,371 |
| Sum of median fit times | 5,861 ms | 5,770 ms |

The split returned a smaller rank in every pair, with 4.1% fewer directions
overall and 1.6% more fit time. It also met tolerance on 442 synthetic cases.
These results support the split for compact TSVD output. They do not
guarantee optimal ranks or accuracy for other inputs or binding rank caps.

For future comparisons, keep the tolerance passed to quantization identical.
Dividing the API argument by `sqrt(2)` changed the quantization resolution at
five of the seven tolerances. Check the returned subspace against the original
matrix and record both intermediate and final ranks.

## INT8 Gram kernel comparison

The [standalone benchmark](intblas/benchmarks/bench_syrk.cu) compares CUTLASS RankK
against the original 512-column cuBLAS loop. [Hyacin](src/hyacin_herk.cpp)
now routes strided batches through [IntBLAS](intblas/src/i8_syrk.cu). On SM80 and
newer, one selector uses the SM count to choose direct RankK or CuTe
with optional [parallel split-K](intblas/README.md#benchmark-only-split-k-selection).
Complex cross-panel products use [full GEMM](intblas/src/i8_gemm.cu).
Earlier cuBLASLt probes found no triangular
I8I32 dispatch on this GPU, and the CUDA Tile variants were slower than cuBLAS.

For column-major signed INT8 A, RankK reads Aᵀ as row-major and writes the
upper triangle of AᵀA in column-major INT32. Use integer epilogue arithmetic
to preserve odd values above 2²⁴. In CUTLASS revision `12e371ab`, the host
wrapper requires `SplitKSerial=true` to accept multiple batches. Runtime
mode `kBatched` still processes the full reduction independently for each
batch. All three shapes use three stages and emitted IMMA and LDGSTS
instructions without register spills.

### Reproduce on an RTX A5000

We used NVHPC 26.11, CUDA 13.4 and CUTLASS `v4.9.0-10-g12e371ab`.

Follow the [hyacin-intblas build instructions](intblas/README.md), then run

```bash
build/intblas/bench_syrk 65536 2048 4 40
```

Arguments are M, N, batch count and timed rounds. Each run checks every
upper-triangle entry against cuBLAS, including a diagonal value of 16,777,217
when M exceeds 1,024. The opposite triangle is unrestricted. CUDA events
measure the full batch after three warmups with rotating method order.
Initialization, transfers and validation are excluded.

| Batches | Rounds | cuBLAS 512 | RankK 128×64×128 | RankK 256×128×64 | RankK 128×128×64 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24 | 2.804 ms | 2.314 ms | 3.104 ms | 2.390 ms |
| 4 | 40 | 9.733 ms | 12.725 ms | 8.264 ms | 7.530 ms |
| 4 (repeat) | 40 | 9.933 ms | 12.819 ms | 8.486 ms | 7.768 ms |
| 8 | 24 | 18.635 ms | 28.289 ms | 16.706 ms | 15.695 ms |

All medians above use M = 65,536 and N = 2,048. All shapes matched exactly,
including a separate M = 1,024, N = 576, three-batch panel remainder test.
Check shorter reductions and end-to-end fit time before retuning dispatch.

## Open experiments

### Calibrate the limb versus CRT selector offline

The [ISC27 manuscript](https://github.com/QxGbM/isc27/blob/HEAD/conference_101719.tex)
reports that Auto chose the faster backend in 21 of 28 global-exponent cases.
All seven misses favored CRT. The real case with three limbs and seven
moduli ties at alpha = 1.5. That makes it a useful test case, but the
measurements do not establish a new universal default.

- [ ] Add a small compiled benchmark with a Python driver. Run identical
  seeded inputs with `HYACIN_GRAM_ALGORITHM=L`, `C` and `A`. Set options
  before `hyacinCreate`. Log the actual path, segment groups, limb and
  modulus counts, rank, residual and timings. Exclude unsupported CRT cases.
- [ ] Sweep `HYACIN_STRIDE_BATCH_PERF_PENALTY` around 1.3 and 1.5. This is
  the batching cost in `gram_algorithm` in [hyacin_herk.cpp](src/hyacin_herk.cpp).
  Hold quantization and solver settings fixed. Compare global and local
  exponents separately, including real and complex inputs, narrow and wide
  Gram matrices, and partial segments.
- [ ] Score held-out shapes by median and worst-case slowdown relative to
  the faster accurate forced backend. Report both Gram and full-fit times.
  A near tie matters less than an expensive miss. Check whether mixed local
  choices beat both fixed paths.
- [ ] Compare one fitted alpha against a small table keyed by GPU, CUDA and
  cuBLAS versions, shape and arithmetic orders. The current model lacks
  Gram width and conversion costs. Keep the simplest model that improves
  held-out results, preserve range checks and use the existing heuristic
  for unknown configurations. Keep Python out of the runtime.

### Investigate software pipelining before fusing INT8 MMA with accumulation

- [ ] Profile the three-stage RankK loop against cuBLAS. Check overlap of
  loads with MMA work, barrier stalls and Tensor Core utilization. Compare
  useful triangle work with the extra entries computed in diagonal panels.
- [ ] Profile the INT32 scratch buffer `W` written by IntBLAS and reread by
  the accumulation kernels in [hyacin_herk.cpp](src/hyacin_herk.cpp).
  Measure DRAM traffic, launches and time per stage before choosing tiles.
- [ ] Start with `gemm_accum_crt_real` and [crt_diag_real.cu](src/crt_diag_real.cu).
  Give each tile ownership of its upper-triangle output and reduce partial
  products modulo the corresponding modulus before storing. Then try
  `gemm_accum_diag` and [limbs_diag.cu](src/limbs_diag.cu) with exact shifts
  and carries. Leave cross terms and complex rotations for separate changes.
- [ ] Compare integer outputs exactly before reconstruction. Exercise
  signed extrema, padding, partial tiles, initial versus accumulated writes
  and reduction lengths just below, at and above each overflow guard.
  Preserve the safe reduction chunks even when a tile spans several chunks.
- [ ] Check register spills, occupancy, peak workspace and full-fit time.
  Enable fusion only for measured wins at equal accuracy. Refit the selector
  after changing the cost of either backend.

### Additional coverage

- [ ] Force both arithmetic paths around the 22-to-23-bit limb transition.
  Compare reconstructed Gram entries with an independent reference and
  check complex conjugation with padded leading dimensions.
- [ ] Exercise a genuinely segmented fit with uneven block widths and a
  zero-rank block. Compare the final residual with an unsegmented fit.
- [ ] Extend the two-GPU check to uneven row partitions with different
  scales. Compare global residuals and ranks with a single-GPU reference.
  Track communication and replicated solver time separately.

## Reproducing a change

For two RTX A5000s, select the NVHPC environment and run from the repo root.

```sh
cmake -S . -B build/check -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON -DUSE_NCCL=ON
cmake --build build/check -j8
CUDA_VISIBLE_DEVICES=0,1 ctest --test-dir build/check --output-on-failure
```

Report skips separately. For performance changes, include the commit, GPU,
toolchain, input seed, dimensions, precision, tolerance, rank cap and settings.
Separate cold start from repeated warm runs and report median and spread.
Use the [timing API](README.md#accuracy-and-performance-settings) for the
distributed, replicated and communication breakdown.

For accuracy, sum local squared residuals and local squared input norms
separately across GPUs, then take the square root of their ratio. For zero
input, check the absolute residual. Report the returned rank alongside the
error so that retaining more directions is visible.
