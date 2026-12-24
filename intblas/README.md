# hyacin-intblas

Shared library for integer matrix products on NVIDIA GPUs.
Link the CMake target `Hyacin::IntBLAS` and include
[hyacin_intblas.h](include/hyacin_intblas.h) from C or C++. CUTLASS types
and tile choices stay private to the implementation.

## C interface

Initialize once on the cuBLAS handle's device. IntBLAS borrows the handle
and its current stream, so the caller retains ownership of both resources.
Use host pointer mode. Reinitialize after changing streams and avoid
concurrent mutation of the borrowed handle. Calls reject stale streams or
a different current device. No IntBLAS teardown is needed.

```c
hyacin_intblas_handle_t h;
cublasStatus_t status = hyacin_intblas_init(&h, blas);
if (status != CUBLAS_STATUS_SUCCESS) return status;
return hyacin_intblas_i8_i32_upper_syrk(
    &h, n, k, a_chunk, lda, stride_a, w, n, stride_w, batches);
```

Hyacin chooses panel layout, overflow-safe reduction chunks and reconstruction.
For a chunk inside taller panels, keep the original leading dimension and
pass batch strides in elements. A single matrix uses batch count one.

## Input dimensions and layout

Use column-major device buffers. GEMM overwrites C with AᵀB. Upper SYRK
overwrites the upper triangle of C with AᵀA, including the diagonal.
Allocate the full output. The lower triangle may also be written.

| Argument | GEMM | Upper SYRK |
| --- | --- | --- |
| A | K × M, lda ≥ K | K × N, lda ≥ K |
| B | K × N, ldb ≥ K | Same input as A |
| C (INT32) | M × N, ldc ≥ M | N × N, ldc ≥ N |
| Dimensions and leading dimensions | Positive multiples of 128 | Positive multiples of 128 |
| Batch count | Positive integer | Positive integer |

- Align every matrix pointer to **128 bytes**, including pointers into
  panels. Leading dimensions and batch strides count **elements** of
  the corresponding buffer. Every stride must be a nonnegative multiple
  of 128. Batch counts need no alignment.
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
- INT8 SYRK and both FP16 operations require SM80 or newer. INT8 SYRK
  requires N / 64 ≤ 65535. For FP16, N divided by the selected
  CTA column width (64 or 128) must be ≤ 65535. These three operations
  also require at most 65535 batches.

Keep **all partial and final sums** within signed INT32, including any
ordering of atomic additions. INT8 accepts signed bytes. FP16 accepts
integer values from −512 through 512. The caller is responsible for
choosing a safe K for the input magnitudes. The library does not inspect
device values for overflow.

## Optimization goals

Prefer the smallest set of tile shapes and pipeline depths that covers
the workload. Use runtime split counts to expose parallelism on small
output grids. Keep the custom kernels workspace-free. Add a specialization
only when it closes a repeatable gap across relevant shapes. Check elapsed
time in Hyacin before adopting a faster microbenchmark result.

| Operation | Throughput reference at the same dimensions and batch count | Target | Minimum | K range for tuning |
| --- | --- | ---: | ---: | ---: |
| INT8 → INT32 GEMM | cuBLAS INT8 × INT8 → INT32 GEMM | 95% | 90% | 128–130944 |
| FP16 → INT32 GEMM | cuBLAS FP16 × FP16 → FP32 GEMM | 45% | 40% | 128–32640 |
| Upper SYRK, either input type | IntBLAS GEMM of the same type with M = N | 90% | 80% | Same as the corresponding GEMM |

Evaluate each shape separately. Report the number below the minimum as
well as the median. The tuning ranges use steps of 128. The API does
not enforce these upper bounds or guarantee the performance goals. For example,
K = 32640 requires a smaller magnitude bound than 512 for arbitrary FP16 inputs.
See [FP16 accumulation](#fp16-gemm-with-int32-accumulation).

Count two operations per multiply-add. For batch count B, GEMM executes
`2 B M N K` operations. Score SYRK on [computed throughput](#strided-batched-syrk),
including redundant work in active diagonal tiles. With diagonal width D,
the ratio is `(N + D) / (2 N) × GEMM time / SYRK time`. Both FP16 tile
shapes cover full 128-wide diagonal squares. Include any clear and atomic
reduction time. Track useful throughput separately for Hyacin so extra
work cannot be mistaken for a shorter runtime.

## INT8 dispatch

On SM80 and newer, [INT8 GEMM](src/i8_gemm.cu) uses one 64×64×64 three-stage CuTe kernel
for small grids with K up to 130944. Count (M / 128) × (N / 128) × batches
output tiles. The limit is four tiles through K = 8192 and two above it.
Use one partition through K = 2048, four below 8192 after that, and sixteen
from 8192 onward. Split launches clear the output on the handle stream
and accumulate with INT32 atomics. The thresholds were measured on an RTX 5080.
Other cases use `cublasGemmEx` for one matrix and
`cublasGemmStridedBatchedEx` for multiple matrices. INT8 upper SYRK uses
workspace-free CuTe or CUTLASS RankK on SM80 and newer.

The [SYRK selector](src/syrk_plan.hpp) counts the upper-triangle 128×128 tiles across
batches. With t = N / 128, there are T = batches × t(t + 1) / 2 active
tiles. All architectures use the same rule, tuned on an RTX 5080.

- For more than one tile per SM, use a single 128×128×64 RankK
  specialization. When the grid has fewer than 1.5 tiles per SM and
  K ≥ 8192, the short second wave can leave SMs idle. In that interval
  reuse 128×128×64 CuTe with two partitions for K < 16384 and four
  partitions otherwise.
- For up to one tile per SM, use [CuTe](src/i8_syrk_cute.cu) with either
  64×64×64 or 128×128×64 CTAs. Use 64-wide tiles for N = 128, K < 8192,
  or T ≤ SMs / 12. Also use them through K = 20480 for T ≤ SMs / 6
  and below K = 16384 for T ≤ SMs / 3. Otherwise use 128-wide tiles.
- In this small-grid regime, allow splitting from K = 2048 for T ≤ SMs / 12,
  K = 4096 for the remaining grids with T ≤ SMs / 3, and K = 8192 above that.
  Count active blocks at the selected width. Target four blocks per SM for
  64-wide tiles when the block count exceeds SMs / 12 and two otherwise.
  Cap the partition count at 32 and at K / (16 × tile width). For T ≤ SMs / 16
  and K ≤ 8192, use K / 512 for the latter cap. One partition skips the clear
  and stores directly.

The CUTLASS `Sm80` tag selects the kernel implementation. The default
build compiles it for each target and includes generic `compute_80` PTX
for driver JIT compilation on newer GPUs. Keep a generic virtual target
(e.g. `80-virtual`) when customizing the architecture list for portability.
An `sm_80` cubin alone cannot run on SM90 or SM100. Architecture-specific
PTX such as `compute_90a` cannot serve as a general fallback either.
See [NVIDIA's CUDA compatibility guidance](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html#application-compatibility-on-blackwell-architecture).

FP16 GEMM and upper SYRK share the [two-stage CuTe implementation](#fp16-gemm-with-int32-accumulation).

## Build and test

IntBLAS requires CMake 3.18 or newer and the CUDA Toolkit with cuBLAS.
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

See the [tuning backlog](CONTRIBUTING.md) for the proposed host-side K
segmentation experiment and A5000 measurements.

[bench_syrk](benchmarks/bench_syrk.cu) compares three preinitialized RankK
operators and public dispatch with the 512-column cuBLAS baseline. Optional
arguments add a run of the production CuTe kernel at a chosen tile width
and split count. Public timings include per-call setup. For signed INT8 inputs
it checks every upper-triangle INT32 entry of AᵀA, including the diagonal.
The lower triangle is unrestricted. CTest covers both a partial panel and a
four-batch full-size case. For performance measurements use more rounds.

```bash
build/intblas/bench_syrk 65536 2048 4 40
# Also time a forced 64×64 tile and 32 parallel K partitions.
build/intblas/bench_syrk 65536 128 1 40 64 32
```

The first argument M is the reduction length K. The remaining
arguments are N, batch count and timed rounds. M must be a multiple of
128 up to 130944 and N a multiple of 128 up to 32768. Timings exclude setup,
validation and three warmup rounds. The executable reports median GPU time
and two rates. Computed TOPS counts all MMA products in active CTAs,
including full diagonal tiles. Useful TOPS counts the required triangle.
For B batches, reduction length K (argument M) and diagonal width D,
these counts are B K N (N + D) and B K N (N + 1) operations respectively.
Subtract B K N (D − 1) for useful work on the padded input. Automatic
RankK uses D = 128. The benchmark counts whole active tiles separately
for the 256×128 comparison kernel, including any edge padding. The cuBLAS
panel rate counts requested GEMM rectangles because internal padding is opaque.
Split-K partitions share K. Clearing and atomic accumulation contribute time
but do not increase the MMA operation count.

### Benchmark-only split-K selection

The public INT8 upper SYRK call always selects its own kernel and split
count. For tuning, the in-tree benchmark accepts an optional tile width
(64 or 128) and split count (1 through K / 64) for a separate CuTe run.
N / tile and batches × splits must each be at most 65535.

One partition stores directly. With multiple partitions a kernel clears
each logical N×N output on the caller's stream, preserving leading-dimension
padding and batch gaps. A second kernel balances the K / 64 stages across
partitions and atomically adds their INT32 partials to the output. Each
partition uses the original leading dimension and batch stride. No
repacking, extra allocation or change in CRT order is needed. The caller's
INT32 range requirements still apply. Timings include the clear.

### Workspace-free device launches

The [IntBLAS epilogue adapter](src/full_rank.cuh) keeps CUTLASS RankK's
whole-tile triangle test. It passes `FillMode::kNone` only to the output
iterators, which retain matrix bounds checks. A diagonal CTA therefore
writes its full square, avoiding the per-element triangular store
predicates. This relies on the upper SYRK contract permitting writes
below the diagonal. The CUTLASS headers are unchanged. The three
preinitialized RankK benchmarks still use stock CUTLASS stores.

CUTLASS 4.9's RankK wrapper requests semaphore storage whenever the batch
count exceeds one. Its kernel uses those semaphores only for serial split-K
in `kGemm` mode. [IntBLAS](src/i8_syrk.cu) passes the full K to each independent
`kBatched` tile and launches the underlying RankK kernel directly. Recheck
this assumption and the kernel parameter layout when upgrading CUTLASS.
The benchmark still allocates the reference operators' workspace before timing.

The benchmark and [INT8 SYRK dispatcher](src/i8_syrk.cu) use the same
[CuTe launcher](src/i8_syrk_cute.cu). The [shared mainloop](src/i8_cute.cuh)
uses a three-stage SM80 collective with 16-byte asynchronous loads.
SYRK skips CTAs below the diagonal. The
[graph capture test](tests/check_workspace.cpp) checks for one kernel
node on direct calls and two on split calls, with no allocation or free.

Historical timings with the earlier batch-count selector, in median
milliseconds on one RTX A5000 at M = 65,536 and N = 2,048 over 40
rounds per method. All required INT32 entries matched exactly.

| Batches | cuBLAS 512 | Original CuTe | Preinitialized RankK, best shape | Public direct RankK |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.869 | 2.668 | 2.356 | 2.348 |
| 4 | 10.086 | 9.540 | 7.904 | 7.898 |
| 4 (repeat) | 10.220 | 9.609 | 7.995 | 7.963 |
| 8 | 19.359 | 20.312 | 15.997 | 16.433 |

## FP16 GEMM with INT32 accumulation

Both operations accept integer-valued FP16 inputs in `[-512, 512]`.
Each 64-term
partial sum is exact in FP32 because 64 × 512² = 2²⁴. The kernel converts
each partial to INT32 before adding it to the running total. Callers must
keep the running and final sums within signed INT32. At the maximum input
magnitude, 8064 is the largest multiple of 128 safe for arbitrary signs.

On SM80 or newer, the two-stage CuTe kernel overlaps asynchronous loads
with tensor operations. It uses 128×128×64 tiles when both output dimensions
exceed 4096 and 128×64×64 otherwise. The 64-term conversion interval is
independent of the public 128-element layout requirement.

[check_f16i32_gemm](tests/check_f16i32_gemm.cu) compares the public GEMM
and a serial split-K reference against integer cuBLAS on signed INT8
inputs. Separate GEMM and upper SYRK cases exercise the wider input range,
including a dot product of 2²⁴ + 1 that would lose a unit if converted
only after the full reduction.
