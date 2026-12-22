// Adapted from QxGbM/numeric-bench tests/hyacin_checks.cpp and tests/hss_hyacin_checks.cu.
#include <hyacin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

struct Handle {
  hyacinHandle_t value{};
  Handle() { hyacinCreate(&value); }
  ~Handle() { hyacinDestroy(&value); }
};

template <class T>
struct Buffer {
  T* data = nullptr;
  explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
  explicit Buffer(const std::vector<T>& values) : Buffer(values.size()) {
    check(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void verify(const std::vector<T>& original) const {
    std::vector<T> copy(original.size());
    const size_t bytes = original.size() * sizeof(T);
    check(cudaMemcpy(copy.data(), data, bytes, cudaMemcpyDeviceToHost));
    require(std::memcmp(copy.data(), original.data(), bytes) == 0, "Projection modified its input");
  }
};

template <class T, class Make>
void projection(const hyacinHandle_t* handle, hyacinPrecision_t type, bool complex, Make make) {
  std::cout << "Checking projection for precision " << type << std::endl;
  // Padding must be ignored even when it dominates the norm.
  std::vector<T> a(10, make(999, 0)), adjoint(9, make(999, 0)), v(6, make(999, 0));
  for (int j = 0; j < 2; ++j) {
    for (int i = 0; i < 3; ++i) {
      a[i + 5*j] = make(1 + i + 3*j, 1);
      adjoint[j + 3*i] = make(1 + i + 3*j, -1);
    }
  }
  v[0] = v[3] = complex ? make(0, 2) : make(-2, 0);
  v[1] = make(0, 0);
  v[4] = make(1, 0);
  Buffer<T> input(a), transposed(adjoint), basis(v);
  for (char op : {'N', 'C'}) {
    auto residual = [&](int rank) {
      return hyacinCheckNorm(handle, op, 3, 2, op == 'N' ? input.data : transposed.data,
                             op == 'N' ? 5 : 3, rank, rank ? basis.data : nullptr, rank ? 3 : 0, type);
    };
    require(std::abs(residual(0) - (complex ? 97. : 91.)) < 1.e-10, "Incorrect squared norm");
    require(std::abs(residual(1) - (complex ? 80. : 77.)) < 1.e-10, "Incorrect rank-one projection");
    require(std::abs(residual(2)) < 1.e-12, "Nonorthogonal basis should span the full space");
  }
  input.verify(a);
  transposed.verify(adjoint);
  basis.verify(v);
}

template <class T>
void scalar_norm(const hyacinHandle_t* handle, T value, hyacinPrecision_t type) {
  Buffer<T> input(std::vector<T>{value});
  const double result = hyacinCheckNorm(handle, 'N', 1, 1, input.data, 1, 0, nullptr, 0, type);
  const double expected = double(value) * double(value);
  require(std::abs(result / expected - 1.) < 1.e-12, "Norm overflowed or underflowed in storage precision");
}

void check_projection() {
  Handle handle;
  projection<double>(&handle.value, HYACIN_F64, false, [](double x, double) { return x; });
  projection<float>(&handle.value, HYACIN_F32, false, [](float x, float) { return x; });
  projection<__half>(&handle.value, HYACIN_F16, false, [](float x, float) { return __float2half(x); });
  projection<cuDoubleComplex>(&handle.value, HYACIN_F64_COMPLEX, true, make_cuDoubleComplex);
  projection<cuComplex>(&handle.value, HYACIN_F32_COMPLEX, true, make_cuComplex);
  projection<__half2>(&handle.value, HYACIN_F16_COMPLEX, true, __floats2half2_rn);
  scalar_norm(&handle.value, 1.e20f, HYACIN_F32);
  scalar_norm(&handle.value, __double2half(1.e-4), HYACIN_F16);
}

template <class T>
void fit(const hyacinHandle_t* handle, int rows, int cols, hyacinPrecision_t type) {
  std::vector<T> a(rows * cols);
  for (int j = 0; j < cols; ++j) {
    for (int i = 0; i < rows; ++i) {
      if constexpr (std::is_same_v<T, double>) {
        a[i + j*rows] = (1. + .2*i) * (.5 + .3*j) + .1 * std::sin(i + .2) * std::cos(j + .4);
      } else {
        const T u(1. + .2*i, .1*i), v(.5 + .3*j, -.2*j);
        const T x(std::sin(i + .2), std::cos(i + .3)), y(std::cos(j + .4), std::sin(j + .5));
        a[i + j*rows] = u*v + .1*x*y;
      }
    }
  }
  Buffer<T> input(a), basis(cols * cols);
  Buffer<double> singular(cols);
  const int rank = hyacinTsvdFit(handle, 1.e-8, 'N', rows, cols, cols, input.data, rows,
                                  singular.data, basis.data, cols, rows, type);
  require(rank == 2, "Expected rank two for the sum of two outer products");
  std::vector<T> v(cols * rank);
  check(cudaMemcpy(v.data(), basis.data, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
  // Compute A V V^H independently of the library's projection routine.
  double error = 0., norm = 0.;
  for (int i = 0; i < rows; ++i) {
    std::vector<T> compact(rank);
    for (int k = 0; k < rank; ++k)
      for (int j = 0; j < cols; ++j)
        compact[k] += a[i + j*rows] * v[j + k*cols];
    for (int j = 0; j < cols; ++j) {
      std::complex<double> reconstructed{};
      for (int k = 0; k < rank; ++k)
        reconstructed += compact[k] * std::conj(v[j + k*cols]);
      error += std::norm(a[i + j*rows] - reconstructed);
      norm += std::norm(a[i + j*rows]);
    }
  }
  require(std::sqrt(error / norm) < 1.e-8, "TSVD reconstruction exceeded tolerance");
}

void check_single_column() {
  Handle handle;
  Buffer<double> basis(1), singular(1), interpolation(1);
  Buffer<int32_t> pivot(1);
  for (int expected : {0, 1}) {
    // The nonzero column has norm 5. Use absolute residuals for both cases.
    Buffer<double> input(std::vector<double>{3. * expected, 4. * expected, 0.});
    auto check_fit = [&](int rank, const double* vectors) {
      if (rank != expected) {
        std::cerr << "Returned rank " << rank << ", expected " << expected << '\n';
        std::exit(EXIT_FAILURE);
      }
      const double residual = hyacinCheckNorm(&handle.value, 'N', 3, 1, input.data, 3,
                                               rank, vectors, 1, HYACIN_F64);
      require(std::sqrt(residual) < 1.e-8, "Incorrect single-column projection");
    };
    std::cout << "Single-column TSVD, expected rank " << expected << std::endl;
    check_fit(hyacinTsvdFit(&handle.value, 1.e-8, 'N', 3, 1, 1, input.data, 3,
                            singular.data, basis.data, 1, 3, HYACIN_F64), basis.data);
    if (expected == 1) {
      double sigma;
      check(cudaMemcpy(&sigma, singular.data, sizeof(sigma), cudaMemcpyDeviceToHost));
      require(std::abs(sigma - 5.) < 1.e-8, "Incorrect single-column singular value");
    }

    std::cout << "Single-column interpolation, expected rank " << expected << std::endl;
    check_fit(hyacinInterpolateFit(&handle.value, 1.e-8, 'N', 3, 1, 1, input.data, 3,
                                   pivot.data, interpolation.data, 1, 3, HYACIN_F64), interpolation.data);
    if (expected == 1) {
      int32_t index;
      check(cudaMemcpy(&index, pivot.data, sizeof(index), cudaMemcpyDeviceToHost));
      require(index == 1, "Single-column pivot must be one-based");
    }
  }
}

void check_rank_case(const hyacinHandle_t* handle, const std::vector<double>& matrix,
                     int n, int cap, int expected, double residual, double eps = 1.e-8) {
  Buffer<double> input(matrix), singular(cap);
  Buffer<int32_t> pivots(n);
  for (bool interpolate : {true, false}) {
    // Reserve a guard column so an extra pivot is detected without an invalid write.
    constexpr double sentinel = -999.;
    Buffer<double> basis(std::vector<double>(n * (cap + 1), sentinel));
    const int rank = interpolate
      ? hyacinInterpolateFit(handle, eps, 'N', n, n, cap, input.data, n, pivots.data, basis.data, n, n, HYACIN_F64)
      : hyacinTsvdFit(handle, eps, 'N', n, n, cap, input.data, n, singular.data, basis.data, n, n, HYACIN_F64);
    std::vector<double> guard(n);
    check(cudaMemcpy(guard.data(), basis.data + n * cap, n * sizeof(double), cudaMemcpyDeviceToHost));
    const bool intact = std::all_of(guard.begin(), guard.end(), [](double x) { return x == sentinel; });
    if (rank != expected || !intact) {
      std::cerr << (interpolate ? "Interpolation" : "TSVD") << " N=" << n << " K=" << cap
                << " rank=" << rank << " expected=" << expected
                << " guard intact=" << intact << '\n';
      std::exit(EXIT_FAILURE);
    }
    const double squared = hyacinCheckNorm(handle, 'N', n, n, input.data, n, rank, basis.data, n, HYACIN_F64);
    require(std::abs(std::sqrt(squared) - residual) < 1.e-8, "Incorrect absolute residual under rank cap");
  }
}

void check_shared_energy() {
  Handle handle;
  handle.value.JacobiSVDSweeps = 0;
  // The full budget is 101.45. The split budget (50.725) is smaller than
  // the last diagonal, so both stages must keep all three directions.
  for (int early : {0, 1}) {
    handle.value.QRCPTruncateRank = early;
    Buffer<double> gram(std::vector<double>{10000,0,0, 0,81,0, 0,0,64}), basis(9), singular(3);
    const int rank = hyacinXGevd(&handle.value, 0.1, 3, 3, HYACIN_F64, basis.data, 3,
                                 singular.data, HYACIN_F64, gram.data, 3);
    const int expected = early ? 3 : 2;
    require(rank == expected, "Incorrect TSVD truncation budget");
  }
}

void check_energy_scan() {
  Handle handle;
  handle.value.JacobiSVDSweeps = 0;
  // Cross the 512-value scan boundary. The final energy is smaller than
  // one FP64 ulp of the prefix but larger than the allowed discarded energy.
  constexpr int n = 513;
  std::vector<double> diagonal(n * n);
  for (int i = 0; i < n; ++i) diagonal[i * (n + 1)] = 1.;
  diagonal.back() = std::ldexp(1., -80);
  Buffer<double> gram(diagonal), basis(n * n), singular(n);
  const int rank = hyacinXGevd(&handle.value, 1.e-14, n, n, HYACIN_F64, basis.data, n,
                               singular.data, HYACIN_F64, gram.data, n);
  require(rank == n, "Lost the last direction across the scan boundary");
}

void check_rank_caps() {
  Handle handle;
  for (int n = 2; n <= 8; ++n) {
    std::vector<double> diagonal(n * n);
    for (int rank = 0; rank <= n; ++rank) {
      if (rank > 0) diagonal[(rank - 1) * (n + 1)] = n - rank + 1;
      for (int cap = 1; cap <= n; ++cap) {
        // The discarded diagonal entries give the exact squared residual.
        double squared = 0.;
        for (int i = cap; i < rank; ++i) squared += (n - i) * (n - i);
        check_rank_case(&handle.value, diagonal, n, cap, std::min(rank, cap), std::sqrt(squared));
      }
    }
  }
  // A duplicate column and a positive final pivot below the tolerance.
  check_rank_case(&handle.value, {4,0,0, 0,2,0, 0,2,0}, 3, 3, 2, 0.);
  check_rank_case(&handle.value, {4,0,0, 0,2,0, 0,0,1./1024}, 3, 3, 2, 1./1024, 1.e-3);
}

#ifndef HYACIN_BUILD_NO_NCCL
void distributed_fit(int device, ncclComm_t comm) {
  check(cudaSetDevice(device));
  Handle handle;
  handle.value.ncclComm = comm;
  // Each GPU sees only two of the four nonzero diagonal entries.
  std::vector<double> a(5 * 6);
  for (int i = 0; i < 2; ++i) {
    const int column = 2*device + i;
    a[i + 5*column] = 4. - column;
  }
  Buffer<double> input(a), basis(36), singular(6);
  const int rank = hyacinTsvdFit(&handle.value, 1.e-8, 'N', 5, 6, 6, input.data, 5,
                                  singular.data, basis.data, 6, 10, HYACIN_F64);
  require(rank == 4, "Distributed fit must recover global rank four");
  double values[4];
  check(cudaMemcpy(values, singular.data, sizeof(values), cudaMemcpyDeviceToHost));
  for (int i = 0; i < rank; ++i)
    require(std::abs(values[i] - (4. - i)) < 1.e-8, "Incorrect global singular value");
}

void check_distributed() {
  ncclComm_t comms[2];
  const auto status = ncclCommInitAll(comms, 2, nullptr);
  require(status == ncclSuccess, ncclGetErrorString(status));
  std::thread peer(distributed_fit, 1, comms[1]);
  distributed_fit(0, comms[0]);
  peer.join();
  for (auto comm : comms)
    require(ncclCommDestroy(comm) == ncclSuccess, "NCCL teardown failed");
}
#endif

} // namespace

int main(int argc, char** argv) {
  require(argc == 2, "Expected a check name");
  const std::string_view name(argv[1]);
  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
      (status == cudaSuccess && count < (name == "distributed" ? 2 : 1))) {
    std::cout << "Insufficient visible CUDA devices for " << name << '\n';
    return 77;
  }
  check(status);
  if (name == "projection") {
    check_projection();
  } else if (name == "single_column") {
    check_single_column();
  } else if (name == "shared_energy") {
    check_shared_energy();
  } else if (name == "energy_scan") {
    check_energy_scan();
  } else if (name == "rank_caps") {
    check_rank_caps();
  } else if (name == "fit") {
    Handle handle;
    fit<double>(&handle.value, 10, 6, HYACIN_F64);
    fit<double>(&handle.value, 6, 10, HYACIN_F64);
    fit<std::complex<double>>(&handle.value, 10, 6, HYACIN_F64_COMPLEX);
    fit<std::complex<double>>(&handle.value, 6, 10, HYACIN_F64_COMPLEX);
#ifndef HYACIN_BUILD_NO_NCCL
  } else if (name == "distributed") {
    check_distributed();
#endif
  } else {
    require(false, "Unknown check");
  }
}
