# IntBLAS tuning backlog

## Two-stage FP16 GEMM and upper SYRK

The [SM80-family CuTe kernels](src/f16.cu) were measured on an NVIDIA
RTX A5000 (Ampere, compiled for `sm_86`). Both CTA shapes convert FP32
partials to INT32 every 64 terms. This keeps integer inputs up to ±512
exact within each partial and allows wider limbs in Ozaki schemes.

| M = N = K | CTA M × N × K | GEMM TFLOP/s | Upper SYRK TFLOP/s |
|---:|---:|---:|---:|
| 2048 | 128 × 64 × 64 | 67.38 | 51.81 |
| 4096 | 128 × 64 × 64 | 53.09 | 51.16 |
| 8192 | 128 × 128 × 64 | 54.20 | 52.97 |

These historical measurements predate pointer-batched SYRK. They are effective rates for one tightly packed matrix per call. Count
`2MNK` operations for GEMM and `N(N+1)K` for upper SYRK, excluding any
extra work below the diagonal. The benchmark alternated call order and
used median CUDA event times after two warm-up rounds, with 20 measured
rounds at 2048 and 4096 and 10 at 8192. Inputs were integers in
[-127, 127] stored in FP16. All required entries matched cuBLAS INT8
GEMM with INT32 accumulation exactly.

- [ ] Repeat on SM120 with the same shapes and conversion interval.
  Compare each rate with its A5000 baseline and record registers per
  thread and resident CTAs per SM. On the A5000, the rectangular kernel
  used 124 registers per thread and 48 KiB of shared memory per CTA,
  allowing two CTAs per SM.

## Outer split-K in pointer-batched SYRK

- [ ] Compare the automatic pointer GEMM plan with explicit outer splits
  for long INT8 upper SYRK reductions. Keep this independent of Hyacin's CRT
  modulus selection, limb pooling and INT32 overflow checks.

### A5000 measurements

On an RTX A5000 (SM86), the ISC27 Gaussian case with ℓ = 0.2, M = 131072,
N = 2048, ε = 1e-10 and `GramSegmentK = 2048` assigned 73728 rows to CRT.
The two limb groups were unchanged. A temporary Hyacin build varied the
CRT chunk size at fixed order. Median Gram times over 24 runs were

| CRT order | CRT chunks × rows | Gram time |
|---:|---:|---:|
| 13 | 1 × 73728 | 59.04 ms |
| 13 | 9 × 8192 | 48.38 ms |
| 12 | 9 × 8192 | 46.55 ms |

At fixed order 13, shorter chunks saved 10.66 ms. Removing one modulus
saved another 1.83 ms. These are whole Gram timings, including quantization
and CRT reconstruction. The experiment repacked each chunk. An internal
IntBLAS loop would normally retain the original leading dimension and
batch stride, so its benefit still needs measurement.

### Proposed experiment

1. Run [bench_syrk.cu](benchmarks/bench_syrk.cu) with a fixed batch
   count of 13 and N = 2048. Sweep K over 2048, 4096, 8192, 16384, 32768,
   49152, 65536, 73728, 98304 and 130816. For each total K, compare the
   automatic plan with forced tile sizes and outer split counts.
2. Compare strided subviews with packed chunks. Include launch, output
   accumulation and any packing costs. Verify the upper triangle bit for
   bit against the unsplit result, including a short final chunk. Preserve
   the public overwrite semantics and exact INT32 accumulation.
3. Check that each launch has enough CTAs to cover the SMs across matrix
   tiles and batches. Use Nsight Compute to measure achieved occupancy,
   L2 hit rate and DRAM traffic. Improved cache reuse is a hypothesis.
4. Repeat across N, batch counts and GPU architectures before choosing
   a dispatch threshold. Confirm any gain in end-to-end Gram timing.
