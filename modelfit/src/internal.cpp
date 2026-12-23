#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>
#include "tessbin.hpp"


namespace py = pybind11;
using namespace pybind11::literals;

namespace {

  // Constants that never change
  constexpr double LN10  = 2.302585092994046;
  constexpr double LN2   = 0.6931471805599453;
  constexpr double S     = 0.02;
  constexpr double INV_S = 1.0 / S;

  // Flare plateau slope and the widths of its two breaks
  constexpr double ALPHA2 = 0.0;
  constexpr double S1     = 0.1;
  constexpr double S2     = 0.1;

  double softplus(double x) {  // ln(1+e^x)
    return std::fmax(x, 0.0) + std::log1p(std::exp(-std::fabs(x)));
  }

  // Forward shock SBPL using F ~ t^{+alpha} (positive = rising, negative = decaying)
  struct fwd {
    double lnF0, lntb, a1, c;
    fwd(double logF0, double logtb, double k, double p) {
      const double a2   = -(12*p - 12 - 3*p*k + 5*k) / (4.0 * (4.0 - k));
      lnF0 = logF0 * LN10;
      lntb = logtb * LN10;
      a1   = (2.0 - k) / (4.0 - k);
      c    = (a2 - a1) * S;
    }
    double operator()(double t) const {
      if (t <= 0.0) return 0.0;
      double lx = std::log(t) - lntb;
      return std::exp(lnF0 + a1 * lx + c * (softplus(lx * INV_S) - LN2));
    }
  };

  // Double smoothly broken power law in t - tref, rising as (t - tref)^alpha1,
  // then flat, then decaying as (t - tref)^alpha3. Normalized to Fb1 at tb1.
  struct flare {
    double lnFb1, tref, lnb1, lnb2, alpha1, alpha3, norm2;
    flare(double logFb1, double tref, double tb1, double tb2, double alpha1, double alpha3) {
      lnFb1 = logFb1 * LN10;
      this->tref = tref;
      lnb1 = std::log(tb1 - tref);
      lnb2 = std::log(tb2 - tref);
      this->alpha1 = alpha1;
      this->alpha3 = alpha3;
      norm2 = softplus((lnb1 - lnb2) / S2);
    }
    double operator()(double t) const {
      if (t <= tref) return 0.0;
      const double lu = std::log(t - tref);
      return std::exp(lnFb1
                      + alpha1 * (lu - lnb1)
                      + (ALPHA2 - alpha1) * S1 * (softplus((lu - lnb1) / S1) - LN2)
                      + (alpha3 - ALPHA2) * S2 * (softplus((lu - lnb2) / S2) - norm2));
    }
  };
}


// forcecast + c_style: any float/int array or list gets converted to a contiguous double array
using darray = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::array_t<double> internal_model(darray t, double k, double logF0, double logtb, double p,
                          double tref, double tb1, double tb2, double logFb1,
                          double alpha1, double alpha3){
  if (k < 0.0 || k > 2.0) {
    throw std::invalid_argument("Medium profile index k must be between 0 and 2");
  }
  if (!(tref < tb1 && tb1 < tb2)) {
    throw std::invalid_argument("Require tref < tb1 < tb2");
  }
  auto tin = t.unchecked<1>();   //throws if t is not 1-D
  const py::ssize_t n = tin.shape(0);

  py::array_t<double> out(n);
  auto o = out.mutable_unchecked<1>();
  fwd f1(logF0, logtb, k, p);
  flare f2(logFb1, tref, tb1, tb2, alpha1, alpha3);
  const auto flux = [&](double ts){ return f1(ts) + f2(ts); };
  for (py::ssize_t i=0; i<n; ++i) o(i) = tess_bin(tin(i), flux);
  return out;
}

py::array_t<double> internal_batch(darray t, double k, double logF0, double logtb, double p,
                                   darray thetas){
  if (k < 0.0 || k > 2.0) {
    throw std::invalid_argument("Medium profile index k must be between 0 and 2");
  }
  const fwd f1(logF0, logtb, k, p);
  return tess_batch(t, thetas, 6, [&](const double *x){
    if (!(x[0] < x[1] && x[1] < x[2])) {
      throw std::invalid_argument("Require tref < tb1 < tb2");
    }
    return [f1, f2 = flare(x[3], x[0], x[1], x[2], x[4], x[5])](double ts){ return f1(ts) + f2(ts); };
  });
}

py::array_t<double> internal_joint_batch(darray t, double k, darray thetas){
  if (k < 0.0 || k > 2.0) {
    throw std::invalid_argument("Medium profile index k must be between 0 and 2");
  }
  return tess_batch(t, thetas, 9, [&](const double *x){
    if (!(x[3] < x[4] && x[4] < x[5])) {
      throw std::invalid_argument("Require tref < tb1 < tb2");
    }
    return [f1 = fwd(x[0], x[1], k, x[2]),
            f2 = flare(x[6], x[3], x[4], x[5], x[7], x[8])]
           (double ts){ return f1(ts) + f2(ts); };
  });
}

void register_internal(py::module_ &m){
  m.def("internal", &internal_model, "t"_a, "k"_a, "logF0"_a, "logtb"_a, "p"_a,
        "tref"_a, "tb1"_a, "tb2"_a, "logFb1"_a, "alpha1"_a, "alpha3"_a,
        "Compute model flux at times t");
  m.def("internal_batch", &internal_batch, "t"_a, "k"_a, "logF0"_a, "logtb"_a, "p"_a, "thetas"_a,
        "internal() for each row of thetas, threaded");
  m.def("internal_joint_batch", &internal_joint_batch, "t"_a, "k"_a, "thetas"_a,
        "joint 9-param internal() for each row of thetas, threaded");
}
