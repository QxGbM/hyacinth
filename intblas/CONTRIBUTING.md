# IntBLAS tuning backlog

## Host-side K segmentation for CUTLASS RankK

- [ ] Evaluate splitting long INT8 upper SYRK reductions into multiple
  RankK launches inside IntBLAS. Keep this independent of Hyacin's CRT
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

1. Extend [bench_syrk.cu](benchmarks/bench_syrk.cu) with a fixed batch
   count of 13 and N = 2048. Sweep K over 2048, 4096, 8192, 16384, 32768,
   49152, 65536, 73728, 98304 and 130944. For each total K, compare one
   launch with a host loop that performs the same total reduction.
2. Compare strided subviews with packed chunks. Include launch, output
   accumulation and any packing costs. Verify the upper triangle bit for
   bit against the unsplit result, including a short final chunk. Preserve
   the public overwrite semantics and exact INT32 accumulation.
3. Check that each launch has enough CTAs to cover the SMs across matrix
   tiles and batches. Use Nsight Compute to measure achieved occupancy,
   L2 hit rate and DRAM traffic. Improved cache reuse is a hypothesis.
4. Repeat across N, batch counts and GPU architectures before choosing
   a dispatch threshold. Confirm any gain in end-to-end Gram timing.
