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
The handle caches device ID, SM version and SM count. The current selector
uses SM version and batch count. SM count is available for future tuning.

INT8 GEMM uses `cublasGemmEx` for one matrix and
`cublasGemmStridedBatchedEx` for multiple matrices.
On SM86, aligned INT8 upper SYRK defaults to a
workspace-free CUTLASS RankK launch in `kBatched` mode. It uses 128×64×128
for one matrix and 128×128×64 for multiple matrices. Other cases use the
blocked cuBLAS path subject to cuBLAS layout constraints.

The public FP16 paths use the CuTe device kernel for both GEMM and upper
SYRK. The host split-K implementation remains a test reference.

## Build and test

IntBLAS requires CMake 3.18 or newer, the CUDA Toolkit with cuBLAS and
the installed `NvidiaCutlass` CMake package. The build uses the header-only
target `nvidia::cutlass::cutlass` privately. A source checkout can be installed
with the following commands, tested with NVHPC 26.11, CUDA 13.4 and
CUTLASS 4.9 (`12e371ab`) on SM86.

```bash
cmake -S "$HOME/cutlass" -B build/cutlass \
  -DCMAKE_CXX_COMPILER=nvc++ -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCUTLASS_NVCC_ARCHS=86 -DCUTLASS_ENABLE_HEADERS_ONLY=ON \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/cutlass-prefix"
cmake --install build/cutlass
```

Set `NvidiaCutlass_DIR` to the directory containing `NvidiaCutlassConfig.cmake`.
Some installations use `lib` in place of `lib64`. Omit this option when the
package is already on CMake's search path.

From the repository root, run

```bash
cmake -S intblas -B build/intblas \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=nvc \
  -DCMAKE_CXX_COMPILER=nvc++ \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNvidiaCutlass_DIR="$PWD/build/cutlass-prefix/lib64/cmake/NvidiaCutlass"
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

The parent always builds and installs IntBLAS. Configure it with the same
`NvidiaCutlass_DIR`. Use the parent's build and install
commands and `find_package(Hyacin CONFIG REQUIRED)`. Both configurations
provide `Hyacin::IntBLAS`. Link it with
`target_link_libraries(my_app PRIVATE Hyacin::IntBLAS)`. Consumers need the
CUDA Toolkit. CUTLASS headers and warning flags stay private to the build.

## Strided batched SYRK

See the [tuning backlog](CONTRIBUTING.md) for the proposed host-side K
segmentation experiment and A5000 measurements.

[bench_syrk](benchmarks/bench_syrk.cu) compares three preinitialized RankK
operators, a CuTe kernel and the public dispatch path with the 512-column
cuBLAS baseline. Public timings include per-call setup. For column-major signed INT8 inputs
it checks every upper-triangle INT32 entry of AᵀA, including the diagonal.
The lower triangle is unrestricted. CTest covers both a partial panel and a
four-batch full-size case. For performance measurements use more rounds.

```bash
build/intblas/bench_syrk 65536 2048 4 40
```

Arguments are M, N, batch count and timed rounds. M must be a multiple of
128 up to 130944 and N a multiple of 64 up to 32768. Timings exclude setup,
validation and three warmup rounds. The executable reports median GPU time
and throughput based on the required triangle only.

### Workspace-free device launches

CUTLASS 4.9's RankK wrapper requests semaphore storage whenever the batch
count exceeds one. Its kernel uses those semaphores only for serial split-K
in `kGemm` mode. [IntBLAS](src/i8.cu) passes the full K to each independent
`kBatched` tile and launches the underlying RankK kernel directly. Recheck
this assumption and the kernel parameter layout when upgrading CUTLASS.
The benchmark still allocates the reference operators' workspace before timing.

The [INT8 CuTe experiment](benchmarks/cute_syrk.cu) is linked only into
the benchmark and graph capture test. It uses a CUTLASS three-stage SM80
collective with CuTe INT8 MMA, 16-byte asynchronous loads and direct INT32
stores. It uses 48 KiB of shared memory for 128×128 tiles and 24 KiB for
64×64 tiles. Both paths skip CTAs below the diagonal. The
[graph capture test](tests/check_workspace.cpp) checks for exactly one
kernel node per call with no stream-ordered allocation, clear or free.

Median milliseconds on one RTX A5000 at M = 65,536 and N = 2,048 over 40
rounds per method. All required INT32 entries matched exactly.

| Batches | cuBLAS 512 | CuTe | Preinitialized RankK, best shape | Public direct RankK |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.869 | 2.668 | 2.356 | 2.348 |
| 4 | 10.086 | 9.540 | 7.904 | 7.898 |
| 4 (repeat) | 10.220 | 9.609 | 7.995 | 7.963 |
| 8 | 19.359 | 20.312 | 15.997 | 16.433 |

## FP16 GEMM with INT32 accumulation

[check_f16i32_gemm](tests/check_f16i32_gemm.cu) compares CUTLASS serial
split-K and the CuTe `f16_i32_gemm_kernel` with an integer cuBLAS reference. Inputs
are signed INT8 values represented exactly in FP16. Each 256-term segment
has absolute sum bounded by 256 × 128² = 2²², so its integer partial sum
fits exactly in FP32. Each partial is converted to INT32 before accumulation
across segments. The test checks all entries, including a dot product of
2²⁴ + 1 that would lose a unit if converted only after the full reduction.
