# hyacin-intblas

Shared library for integer matrix products on NVIDIA GPUs.
Link the CMake target `Hyacin::IntBLAS` and include
[hyacin_intblas.h](include/hyacin_intblas.h) from C or C++. CUTLASS types
and tile choices stay private to the implementation.

## C interface

Create a `cublasLtHandle_t` with `cublasLtCreate` and initialize IntBLAS on
the stream's device. Pass the stream explicitly, using null for the default
stream. Supply a non-null CUDA pool with read and write access on that device.
Hyacin supplies its own pool. Standalone callers can use a private pool or
`cudaDeviceGetDefaultMemPool`.

IntBLAS borrows all three resources. Keep them alive until work finishes.
Reinitialize to change a binding. A failed initialization leaves the previous
binding intact. No IntBLAS teardown is needed.

```c
hyacin_intblas_handle_t h;
cublasStatus_t status = hyacin_intblas_init(&h, lt, stream, mempool);
if (status != CUBLAS_STATUS_SUCCESS) return status;
return hyacin_intblas_i8_i32_upper_syrk(
    &h, n, k, a_chunk, lda, stride_a, w, n, stride_w, batches);
```

Hyacin chooses panel layout, overflow-safe reduction chunks and reconstruction.
For a chunk inside taller panels, keep the original leading dimension and
pass batch strides in elements. A single matrix uses batch count one.

## Strided input dimensions and layout

Use column-major device buffers. GEMM overwrites C with AᵀB. Upper SYRK
overwrites the upper triangle of C with AᵀA, including the diagonal.
Allocate the full output. The lower triangle may also be written.

| Argument | GEMM | Upper SYRK |
| --- | --- | --- |
| A | K × M, lda ≥ K | K × N, lda ≥ K |
| B | K × N, ldb ≥ K | Same input as A |
| C (INT32) | M × N, ldc ≥ M | N × N, ldc ≥ N |
| Dimensions and leading dimensions | Positive multiples of 128 | Positive multiples of 256 |
| Batch count | Positive integer | Positive integer |

- Align every matrix pointer to **128 bytes**, including pointers into
  panels. Leading dimensions and batch strides count **elements** of
  the corresponding buffer. Every stride must be a nonnegative multiple
  of 128 for GEMM or 256 for upper SYRK. Batch counts need no alignment.
- For one product use zero strides. A zero input stride broadcasts that
  input. With multiple batches, the output stride must cover at least
  `(N - 1) * ldc + M` elements (replace M with N for SYRK). Keep outputs
  disjoint from one another and from all inputs.
- [Validation](src/handle.cpp) rejects invalid sizes, null matrix pointers,
  short leading dimensions, negative strides and insufficient output
  strides with `CUBLAS_STATUS_INVALID_VALUE`. Otherwise valid calls that
  violate alignment return `CUBLAS_STATUS_NOT_SUPPORTED` before launch.
  Hyacin pads its internal K and N, so callers of Hyacin can pass logical
  sizes. Direct IntBLAS callers supply aligned buffers and dimensions.
- Upper SYRK requires SM80+ with memory pool support and K ≤ 130816.
  FP16 GEMM also requires SM80+. Its grid supports up to 65535 batches
  and 65535 tiles along N. For upper SYRK this batch limit applies to
  the expanded pointer GEMM batch count in each group.

Keep **all partial and final sums** within signed INT32, including any
ordering of atomic additions. INT8 accepts signed bytes. FP16 accepts
integer values from −512 through 512. The caller is responsible for
choosing a safe K for the input magnitudes. The library does not inspect
device values for overflow.

## Pointer-batched GEMM and pooled upper SYRK

Both precisions use the pool bound at initialization for upper SYRK.

| Input | Device pointer arrays | Pool-backed upper triangle |
|---|---|---|
| INT8 | `hyacin_intblas_i8_i32_gemm_batched` | `hyacin_intblas_i8_i32_upper_syrk` |
| Integer FP16 | `hyacin_intblas_f16_i32_gemm_batched` | `hyacin_intblas_f16_i32_upper_syrk` |

GEMM computes `C[i] = A[i]^T B[i] + beta C[i]` with a host integer
beta of 0 or 1. A and B are device arrays of const input pointers.
C is a device array of INT32 pointers. Entries can be noncontiguous and
inputs may repeat. Outputs must be disjoint from each other and from the
inputs. Each array must have natural pointer alignment and each matrix
must be aligned to 16 bytes. Keep the arrays and entries alive through
stream completion. The host checks metadata without inspecting entries.
Alpha and beta are host scalars.

Pointer GEMM uses multiples of 128 for K, lda and ldb and multiples of
64 for N and ldc. M must be a multiple of 64 for INT8 and 128 for FP16.
The standalone INT8 pointer and strided dispatchers share the small-grid rule below.
Automatic selection can use cuBLASLt for larger batches. The FP16
pointer implementation uses the 128 by 64 staged kernel, requires SM80+
and limits N/64 and batch count to 65535.

Rebuild all callers with the new public headers. The initializer now takes
the Lt handle, stream and pool for both GEMM and upper SYRK.

Upper SYRK requires 256-element alignment for N, K, leading dimensions
and batch strides. For example, a caller with N = 384
must provide storage for 512 columns and use a padded output pitch. For
long INT8 reductions Hyacin consumes each overflow-safe result before
processing the next chunk.

## Optimization goals

Prefer the smallest set of tile shapes and pipeline depths that covers
the workload. Use runtime split counts to expose parallelism on small
output grids. Keep partial-tile storage bounded. Add a specialization
only when it closes a repeatable gap across relevant shapes. Check elapsed
time in Hyacin before adopting a faster microbenchmark result.

| Operation | Throughput reference at the same dimensions and batch count | Target | Minimum | K range for tuning |
| --- | --- | ---: | ---: | ---: |
| INT8 → INT32 GEMM | cuBLAS INT8 × INT8 → INT32 GEMM | 95% | 90% | 128–130944 |
| FP16 → INT32 GEMM | cuBLAS FP16 × FP16 → FP32 GEMM | 45% | 40% | 128–32640 |
| Upper SYRK, either input type | IntBLAS GEMM of the same type with M = N | 90% | 80% | 256–130816 (INT8), 256–32512 (FP16) |

Evaluate each shape separately. Report the number below the minimum as
well as the median. Use 128-element steps for strided GEMM and 256 for
upper SYRK. For FP16, adjust input magnitudes to keep the sums in range.

Count two operations per multiply-add. For B panels, GEMM executes
`2 B M N K` operations. Score SYRK on computed throughput including
redundant diagonal work, `2 B K * active_tiles_per_panel * tile_m * tile_n`.
Useful work is `B K N (N + 1)`. Include setup, clear, GEMMs and reduction
in elapsed time.

## INT8 dispatch

Both [INT8 GEMM entry points](include/hyacin_intblas.h) take a final
`int32_t split_k` argument after the batch count. Rebuild callers with
the new header and append zero to retain automatic selection.

| `split_k` | Behavior |
| --- | --- |
| 0 | Automatically choose cuBLASLt or a CuTe tile and split count. |
| 1 | Run one CuTe CTA per output tile and batch, with a direct store. |
| 2 through K/64 | Run exactly this many CTAs per output tile and batch. Accumulate with INT32 atomics. |

```c
// Automatic selection for a strided batch.
hyacin_intblas_i8_i32_gemm(&h, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, batches, 0);
// Five partitions, accumulating into the existing pointer-batched output.
hyacin_intblas_i8_i32_gemm_batched(&h, m, n, k, A, lda, B, ldb, 1, C, ldc, batches, 5);
```

An explicit request uses 128×128 tiles when both output dimensions are
multiples of 128, and 64×64 otherwise. K is divided into 64-element stages.
The first `(K/64) % split_k` partitions each get one extra stage. For example,
K = 2176 and five splits give 7, 7, 7, 7 and 6 stages. A single templated
kernel clears only active output entries before split accumulation with
beta = 0. With beta = 1 pointer GEMM retains the original output.

Negative requests and counts exceeding K/64 return
`CUBLAS_STATUS_INVALID_VALUE`. Explicit launches require SM80+, K ≤ 130944,
and at most 65535 each for `batches * split_k`, `M / tile`, and, when
splitting, `N / 4` for the clear grid. Unsupported launches return
`CUBLAS_STATUS_NOT_SUPPORTED` before writing output. CuTe SYRK passes its own
inner split count through the same public pointer-batched call.

### Automatic selection

On SM80 and newer, the [host selector](src/i8_plan.hpp) uses the total
number of 128×128 output tiles across batches and the SM count. In
RTX A5000 measurements, 64×64 usually wins for small outputs and
short reductions. For longer K or more output tiles, 128×128 reduces
repeated input loads. That path shares SYRK's
wave-fill and split-cost model. The selector keeps cuBLASLt for larger
grids and shapes where extra splits did not consistently help on RTX A5000.

When M or N is a multiple of 64 but not 128, pointer GEMM uses the
64×64 rule. Use CuTe through K = 130944 for at most 16
64×64 output tiles across batches through K = 8192 and eight above it.
Use one partition through K = 2048, four below 8192 after that, and
sixteen from 8192 onward. The [Lt path](src/lt_gemm.hpp) calls
`cublasLtMatmul` with strided layouts for flat buffers and pointer-array
layouts for device pointer batches. It requests one heuristic result with
a 2 GiB workspace limit, then allocates only the requested bytes from the
handle pool on the bound stream. No candidate timing occurs during dispatch.

### RTX A5000 pipeline depth and CTA residency

The [SM80 CuTe kernel](src/i8_cute.cuh) keeps three asynchronous copy
stages (`MainloopSm80CpAsync<3>`). On two 64-SM RTX A5000s (SM86, revision
`fa10507`), six stages increased total time by 0.71% across 1,138 layouts
per GPU (583 strided GEMMs, 213 pointer-batched GEMMs and 342 upper SYRKs).
For calls taking at least 100 µs with three stages, the increase was 0.60%.
Tile sizes and split counts stayed fixed. Percentages compare sums of
median CUDA event times over three passes with a warm memory pool.
All required INT32 output entries matched cuBLAS exactly.

| CuTe tile | Shared memory per CTA, 3 → 6 stages | Max resident CTAs per SM, 3 → 6 stages | Total time change |
|---|---:|---:|---:|
| 64 × 64 × 64 | 24 → 48 KiB | 4 → 2 | +4.42% |
| 128 × 128 × 64 | 48 → 96 KiB | 2 → 1 | +0.63% |

**Separating pipeline depth from residency.** A follow-up compared 51
layouts selected from the sweep with 128-square tiles, 65–256 CTAs
including splits, and at least 8192 K terms per split on average.
Six stages saved 7.46% in aggregate. Reserving the same 96 KiB per CTA
with three stages saved 7.88%. The extra 48 KiB went unused, and
`cuobjdump` confirmed identical GPU instructions for the two three-stage
variants. The lower residency limit reproduced the large gains without
a deeper pipeline.

**One byte crossed the residency threshold.** For strided GEMM with
M = N = 384, K = 49152, batch count 5 and `split_k = 4`, the 128-square
kernel launched 180 CTAs. We replayed the same three-stage CUDA graph,
varying only the unused dynamic shared memory requested by the GEMM
node above its 48 KiB static allocation. Times are medians of 41 shuffled
rounds including the output clear. CTA limits are CUDA occupancy API
predictions.

| Extra bytes per CTA | Max CTAs per SM | GPU 0 | GPU 1 |
|---:|---:|---:|---:|
| 0 | 2 | 673.8 µs | 710.7 µs |
| 1024 | 2 | 678.9 µs | 707.6 µs |
| 1025 | 1 | 483.3 µs | 505.9 µs |
| 49152 | 1 | 483.3 µs | 506.8 µs |

Crossing from 1024 to 1025 bytes cut elapsed time by about 29% on both
GPUs. With batch count 1 (36 CTAs), the same change had no effect.
These timings establish sensitivity to residency for specific grids.
They do not identify which hardware resource limited throughput.
The gains were too shape-dependent to justify adding a residency knob
to the [automatic selector](src/i8_plan.hpp).

### Hopper CuTe specialization

On SM90, builds with a `90a` target use the [WGMMA kernel](src/i8_hopper.cu)
for both strided and pointer-batched CuTe calls. The selector, 64-term K
partition boundaries and INT32 atomic updates stay the same. The goal is
to fill a small output grid with independent K partitions. Lt still handles
the larger grids chosen by the existing selector.

| Output tile | Warp groups per CTA | Pipeline slots | Shared memory per CTA |
|---|---:|---:|---:|
| 64 × 64 | 1 | 6 | 48 KiB |
| 128 × 128 | 2 | 6 | 96 KiB |

Each warp group computes 64 rows with signed INT8 WGMMA instructions.
Asynchronous 16-byte copies fill swizzled shared memory for both operands.
The two groups in a 128-square CTA reuse the same B tile. Even a single
64-term partition is valid. Empty copy groups drain the pipeline without
reading past the end of the partition.

On a 132-SM GH200 (CUDA 13.4), Nsight Systems measured 1.32× aggregate
speedup over the SM80 kernel for 24 CuTe GEMMs taking at least 1 ms
inside upper SYRK. Those tiles used direct stores. For 98 atomic split-K
cases with fewer than 132 output tiles and a baseline of at least 100 µs,
the speedup was 1.51×. These ratios compare sums of median kernel times
at identical tile and split counts. They exclude setup and output clears.

Other devices and builds without a `90a` target use the [SM80 CuTe
implementation](src/i8_cute.cuh). The default build includes generic
`compute_80` PTX for driver JIT compilation on newer GPUs. Keep a generic virtual target
(e.g. `80-virtual`) when customizing the architecture list for portability.
An `sm_80` cubin alone cannot run on SM90 or SM100. Architecture-specific
PTX such as `compute_90a` cannot serve as a general fallback either.
See [NVIDIA's CUDA compatibility guidance](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html#application-compatibility-on-blackwell-architecture).

FP16 GEMM and upper SYRK share the [two-stage CuTe implementation](#fp16-gemm-with-int32-accumulation).

## How upper SYRK uses pointer-batched GEMM

For each panel of A, Hyacin needs the upper triangle of AᵀA. IntBLAS
turns each active output tile into a GEMM batch item. The example shows
two panels with four tiles per side. Each label is a batch index in the
device pointer arrays. Columns advance first, followed by rows, panels
and finally K segments. Blank entries require no work.

```text
               Input panel 0                  Input panel 1
             col 0   1   2   3              col 0   1   2   3
K segment 0    [b00][b01][b02][b03]           [b10][b11][b12][b13]
                    [b04][b05][b06]                [b14][b15][b16]
                         [b07][b08]                     [b17][b18]
                              [b09]                          [b19]

K segment 1    [b20][b21][b22][b23]           [b30][b31][b32][b33]
                    [b24][b25][b26]                [b34][b35][b36]
                         [b27][b28]                     [b37][b38]
                              [b29]                          [b39]
```

For example, `b04` and `b24` contribute to the same diagonal tile of
panel 0 over different ranges of K. A single setup kernel builds both
input pointer arrays and the output pointers. Diagonal tiles are
computed in full. Only the upper triangle is consumed.

The host [planner](src/pointer_syrk.hpp) chooses a logical tile and
divides K into outer slices. The [driver](src/pointer_syrk.cu) passes
each group of equal lengths to INT8 or FP16 pointer GEMM. One logical
tile can cover several physical thread blocks.

```text
                          Strided upper SYRK
                                  |
                   Plan tiles and split counts
                                  |
               Allocate from handle pool, set pointers
                         /                  \
                One outer slice         Multiple outer slices
                         |                  |
                GEMM writes C           GEMM B1, beta = 0
                                            |
                                        GEMM B2, beta = 1 (if needed)
                                            |
                                        Sum B1 slots into C
                         \                  /
                  Free workspace on the same stream
```

**Outer split-K** uses 256-term units. For `J` active tiles across all
panels, the two GEMM batch counts are `J * B1` and `J * B2`, with
`K = B1*K1 + B2*K2` and `B1 >= B2`. For K = 3328 and five slices,
the first GEMM writes three partials per tile. The second adds two more
contributions to existing slots.

```text
                         slot 0       slot 1       slot 2
B1 = 3, K1 = 768         [ 768 ]      [ 768 ]      [ 768 ]
B2 = 2, K2 = 512         [ +512]      [ +512]         |
                            +------------+------------+
                                         |
                                   INT32 sum → C
```

The temporary output needs `J * B1 * tile_m * tile_n` INT32 values.
With a single outer slice the planner needs only pointer arrays.
Any Lt workspace is additional and can share the same allocation.

**Inner split-K** runs inside the CuTe INT8 GEMM kernel. It divides the
reduction into 64-term stages, clears the destination for beta = 0
and adds partial sums with INT32 atomics. With one inner slice the
kernel writes its tile directly. This level needs no partial-tile buffer.

**Automatic INT8 upper SYRK** retains the CuTe rule on every SM80+ device.
Short reductions with small grids use 64-square CuTe tiles. The usual choice
at moderate K is 128-square CuTe. Both use one outer slice and can subdivide
K internally to fill waves. Long reductions transition to the vendor path
at a threshold that depends on the number of 128-square jobs and SM count.

- **SM80 through SM90** retain outer splitting on the vendor path. The
  planner typically uses 256-square tiles or a 256 by 128 rectangle near
  a full wave. When four equal 256-square slices cover a wave, automatic
  INT8 plans cap those outer splits at four. On SM90 the vendor path
  keeps a single 256-square slice when its job count across panels
  reaches three quarters of the SM count (99 jobs on a 132-SM GH200).
  A 256-square job can already supply several physical CTAs. This avoids
  unnecessary partial outputs and reductions on well-filled grids.
- **SM100 and newer** pass full K to cuBLASLt in a single pointer batch on
  the vendor path. For logical tile side T and q = N / T there are
  q(q + 1) / 2 jobs per panel. T is 128 below N = 1536 and 256 otherwise.
  Lt chooses physical CTA dimensions and whether to partition K.

**SM100 is a provisional dispatch cutoff.** For 256 × 256 × 130816
with 468 pointer-array jobs, cuBLASLt 13.8 selected one K partition on
the RTX A5000 (SM86) and GH200 (SM90), and four on the RTX 5080 (SM120).
On GH200, all 53,144 full-K descriptor queries returned one partition
(N = 256…2048 and K = 256…130816 in steps of 256, 1…13 panels).
The GH200 outer planner can still select a single slice for large grids.
Internal split-K on SM100 and SM103 remains unverified.

The benchmark reports `inner=cuBLASLt` for full-K Lt, a positive number
for requested CuTe splits and zero for the standard pointer GEMM selector.
Explicit benchmark tile and split overrides retain the original planner.
FP16 uses the outer split planner on all supported architectures.

For outer splitting the host scores up to 32 parts by logical wave fill, coverage of the SMs,
cost of extra slices and a penalty for a second GEMM. These estimates
were tuned on RTX A5000. The automatic split buffer is bounded by eight
256-square INT32 tiles per SM, or 128 MiB on a 64-SM card.

## Build and test

IntBLAS requires CMake 3.18 or newer and the CUDA Toolkit with cuBLAS and cuBLASLt 12.9+.
Both the standalone and parent builds first look for an installed
`NvidiaCutlass` package. If none is found, CMake uses `FetchContent` to
download the [CUTLASS v4.9.0 release](https://github.com/NVIDIA/cutlass/releases/tag/v4.9.0)
into the build tree and verifies the archive's SHA-256 checksum. Only
the headers are used. No separate CUTLASS build or installation is needed.

To configure offline, use either of these options with the command below.

- For an installed package, set `-DNvidiaCutlass_DIR=/path/to/NvidiaCutlass`
  to the directory containing `NvidiaCutlassConfig.cmake`.
- For a source checkout, set `-DFETCHCONTENT_SOURCE_DIR_CUTLASS="$HOME/cutlass"`.
  If an installed package is also visible, add
  `-DCMAKE_DISABLE_FIND_PACKAGE_NvidiaCutlass=ON` to select the checkout.

From the repository root, run

```bash
cmake -S intblas -B build/intblas \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=nvc \
  -DCMAKE_CXX_COMPILER=nvc++ \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/intblas --parallel 2
(cd build/intblas && ctest --output-on-failure)
```

To build just the library after configuration, run
`cmake --build build/intblas --target hyacin-intblas`.

Set `CMAKE_CXX_COMPILER` on the first configure. Both projects use it as
the CUDA host compiler and enable the same strict compiler warnings.
Architecture selection follows the [parent build](../README.md#build-and-install).
The example selects SM86 for the RTX A5000. CTest runs the
GPU cases serially even with parallel testing. Set `-DBUILD_TESTING=OFF`
to build the library and SYRK benchmark without the test programs.
[check_api.c](tests/check_api.c) checks all four operations against CPU
integer products on a nonblocking stream with padding and multiple batches.

## Install and link

For a standalone install, run
`cmake --install build/intblas --prefix /path/to/intblas`. Set
`CMAKE_PREFIX_PATH` to that prefix in a consuming project and use
`find_package(HyacinIntBLAS CONFIG REQUIRED)`.

The parent always builds and installs IntBLAS. Use the parent's build and
install commands and `find_package(Hyacin CONFIG REQUIRED)`. Both configurations
provide `Hyacin::IntBLAS`. Link it with
`target_link_libraries(my_app PRIVATE Hyacin::IntBLAS)`. Consumers need the
CUDA Toolkit. CUTLASS headers and warning flags stay private to the build.

## Strided batched SYRK

From the standalone build, compare the production plan against cuBLAS,
then exercise a rectangular tile and unequal outer groups.

```bash
# K, N, panels, rounds
build/intblas/bench_syrk 98304 1024 4 15
# Append tile_m, tile_n, outer parts
build/intblas/bench_syrk 3328 768 3 15 128 256 5
```

Each tile dimension can be 64, 128 or 256. Use 0 parts for automatic
outer splitting and 1 to force direct writes. The benchmark warms its
private pool and checks every upper-triangle entry against cuBLAS before
timing. Compare elapsed time and useful TOPS across different tile sizes.

## FP16 GEMM with INT32 accumulation

Both operations accept integer-valued FP16 inputs in `[-512, 512]`.
Each 64-term
partial sum is exact in FP32 because 64 × 512² = 2²⁴. The kernel converts
each partial to INT32 before adding it to the running total. Callers must
keep the running and final sums within signed INT32. At the maximum input
magnitude, the largest safe aligned K is 8064 for strided GEMM and 7936 for SYRK.

On SM80 or newer, the two-stage CuTe kernel overlaps asynchronous loads
with tensor operations. Strided GEMM uses 128×128×64 tiles when both output dimensions
exceed 4096 and 128×64×64 otherwise. The 64-term conversion interval is
independent of the layout alignment. Pointer GEMM uses 128×64×64 tiles.

[check_f16i32_gemm](tests/check_f16i32_gemm.cu) compares the public GEMM
and a serial split-K reference against integer cuBLAS on signed INT8
inputs. Separate GEMM and upper SYRK cases exercise the wider input range,
including a dot product of 2²⁴ + 1 that would lose a unit if converted
only after the full reduction.
