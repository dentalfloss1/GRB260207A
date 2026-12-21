#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>
#include <vector>

// One 200 s TESS bin starting at t_start: 10 blocks of 10 x 2 s subsamples, dropping
// the min and max of each block (replicates TESS's cosmic ray mitigation).
template <class Flux>
inline double tess_bin(double t_start, const Flux &flux) {
  constexpr double SUB_DT = 2.0 / 86400.0;  // 2 s in days
  constexpr int N_BLOCK = 10, BLOCK_LEN = 10;
  double total = 0.0;
  for (int b=0; b<N_BLOCK; ++b){
    double sum = 0.0, lo = INFINITY, hi = -INFINITY;
    for (int s=0; s<BLOCK_LEN; ++s){
      const double ts = t_start + (b*BLOCK_LEN + s + 0.5)*SUB_DT;
      const double fl = flux(ts);
      sum += fl;
      lo = std::fmin(lo, fl);
      hi = std::fmax(hi, fl);
    }
    total += sum - lo - hi;
  }
  return total;
}

// Evaluate many parameter vectors at once, threaded over (row, bin). Every output
// element is computed independently, so the thread count cannot change the result.
// make(row) builds the flux functor for one row of thetas.
template <class Make>
pybind11::array_t<double> tess_batch(
    pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast> t,
    pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast> thetas,
    pybind11::ssize_t ndim, const Make &make) {
  auto tin = t.template unchecked<1>();
  auto th = thetas.template unchecked<2>();
  if (th.shape(1) != ndim) throw std::invalid_argument("thetas has the wrong number of columns");
  const pybind11::ssize_t n = tin.shape(0), m = th.shape(0);
  std::vector<decltype(make(th.data(0, 0)))> flux;
  flux.reserve(m);
  for (pybind11::ssize_t j=0; j<m; ++j) flux.push_back(make(th.data(j, 0)));
  pybind11::array_t<double> out({m, n});
  auto o = out.mutable_unchecked<2>();
  #pragma omp parallel for collapse(2) schedule(static)
  for (pybind11::ssize_t j=0; j<m; ++j)
    for (pybind11::ssize_t i=0; i<n; ++i)
      o(j, i) = tess_bin(tin(i), flux[j]);
  return out;
}
