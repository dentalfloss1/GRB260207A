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

  // All power-law slopes use F ~ t^{+alpha} (positive = rising, negative = decaying).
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
      double u  = lx * INV_S;
      double sp = std::fmax(u, 0.0) + std::log1p(std::exp(-std::fabs(u)));  // ln(1+e^u)

      return std::exp(lnF0 + a1 * lx + c * (sp - LN2));
    }
  };
  struct rev {
    double lnF0, lntb, a1, c;
    rev(double logF0, double logtb, double k, double p, double a1, bool thin = false) {
      double a2;
      if (thin) {
        if (k != 0.0) {
          throw std::invalid_argument("Thin-shell reverse shock decay is only implemented for ISM (k = 0)");
        }
        // Thin-shell ISM (k=0, g=2, nu_m < nu < nu_c; Kobayashi 2000; Kobayashi & Sari 2000)
        a2 = -(27.0*p + 7.0) / 35.0;
      } else {
        // Thick-shell post-crossing decay (ISM k=0: -(73p + 21)/96)
        a2 = -(73*p + 21 - 14*k*p - 6*k) / (24*(4 - k));
      }
      lnF0 = logF0 * LN10;
      lntb = logtb * LN10;
      c    = (a2 - a1) * S;
      this->a1 = a1;

    }
    double operator()(double t) const {
      if (t <= 0.0) return 0.0;
      double lx = std::log(t) - lntb;
      double u  = lx * INV_S;
      double sp = std::fmax(u, 0.0) + std::log1p(std::exp(-std::fabs(u)));  // ln(1+e^u)

      return std::exp(lnF0 + a1 * lx + c * (sp - LN2));
    }
  };
  struct inj {
    double kE_eta, tinj, tend, end_factor;
    inj(double tinj, double tend, double k, double eta, double p)
        : tinj(tinj), tend(tend) {
      const double kE = ((4.0 - k)*(p + 3.0) - 2.0*k) / (4.0*(4.0 - k));
      kE_eta = kE * eta;
      end_factor = std::pow(tend / tinj, kE_eta);
    }
    double operator()(double t) const {
      if (t < tinj) return 1.0;
      else if (t < tend) return std::pow(t / tinj, kE_eta);
      else return end_factor;
    }
  };

  // forcecast + c_style: any float/int array or list gets converted to a contiguous double array
  using darray = py::array_t<double, py::array::c_style | py::array::forcecast>;

  py::array_t<double> injection_model(darray t, double k, double logF0, double logtb, double p,
                            double logF0rev, double logdeltatbrev, double a1,
                            double logtinj, double logdeltatinj, double eta){
    if (k < 0.0 || k > 2.0) {
      throw std::invalid_argument("Medium profile index k must be between 0 and 2");
    }
    auto tin = t.unchecked<1>();   //throws if t is not 1-D
    const py::ssize_t n = tin.shape(0);

    py::array_t<double> out(n);
    auto o = out.mutable_unchecked<1>();
    const double tinj = std::pow(10.0, logtinj);
    const double tend = tinj + std::pow(10.0, logdeltatinj);
    fwd f1(logF0, logtb, k, p);
    rev f2(logF0rev, logdeltatbrev, k, p, a1);
    inj f3(tinj, tend, k, eta, p);
    const auto flux = [&](double ts){ return f1(ts)*f3(ts) + f2(ts - tinj); };
    for (py::ssize_t i=0; i<n; ++i) o(i) = tess_bin(tin(i), flux);
    return out;
  }

  py::array_t<double> injection_batch(darray t, double k, double logF0, double logtb, double p,
                                      darray thetas){
    if (k < 0.0 || k > 2.0) {
      throw std::invalid_argument("Medium profile index k must be between 0 and 2");
    }
    const fwd f1(logF0, logtb, k, p);
    return tess_batch(t, thetas, 6, [&](const double *x){
      const double tinj = std::pow(10.0, x[3]);
      const double tend = tinj + std::pow(10.0, x[4]);
      return [f1, f2 = rev(x[0], x[1], k, p, x[2]), f3 = inj(tinj, tend, k, x[5], p), tinj]
             (double ts){ return f1(ts)*f3(ts) + f2(ts - tinj); };
    });
  }
  py::array_t<double> injection_joint_batch(darray t, double k, darray thetas){
    if (k < 0.0 || k > 2.0) {
      throw std::invalid_argument("Medium profile index k must be between 0 and 2");
    }
    return tess_batch(t, thetas, 9, [&](const double *x){
      const double tinj = std::pow(10.0, x[6]);
      const double tend = tinj + std::pow(10.0, x[7]);
      return [f1 = fwd(x[0], x[1], k, x[2]),
              f2 = rev(x[3], x[4], k, x[2], x[5]),
              f3 = inj(tinj, tend, k, x[8], x[2]), tinj]
             (double ts){ return f1(ts)*f3(ts) + f2(ts - tinj); };
    });
  }

  // Tied-timescale (Delta t_{b,rev} = Delta t_inj) physical ISM (k=0, nu_m < nu < nu_c)
  // thick-shell (a1 = +1/2, a2 = -(73p+21)/96) and thin-shell (a1 = +(6p-3)/2, a2 = -(27p+7)/35) models.
  double shell_rise_a1(double p, bool thin) {
    return thin ? (6.0*p - 3.0) / 2.0 : 0.5;
  }

  py::array_t<double> injection_shell(darray t, double k, double logF0, double logtb, double p,
                                      double logF0rev, double logtinj, double logdt, double eta,
                                      bool thin){
    if (k != 0.0) {
      throw std::invalid_argument("injection_shell physical rise/decay relations are only implemented for ISM (k = 0)");
    }
    auto tin = t.unchecked<1>();
    const py::ssize_t n = tin.shape(0);
    py::array_t<double> out(n);
    auto o = out.mutable_unchecked<1>();
    const double tinj = std::pow(10.0, logtinj);
    const double tend = tinj + std::pow(10.0, logdt);
    const double a1 = shell_rise_a1(p, thin);
    fwd f1(logF0, logtb, k, p);
    rev f2(logF0rev, logdt, k, p, a1, thin);
    inj f3(tinj, tend, k, eta, p);
    const auto flux = [&](double ts){ return f1(ts)*f3(ts) + f2(ts - tinj); };
    for (py::ssize_t i=0; i<n; ++i) o(i) = tess_bin(tin(i), flux);
    return out;
  }

  py::array_t<double> injection_shell_batch(darray t, double k, darray thetas, bool thin){
    if (k != 0.0) {
      throw std::invalid_argument("injection_shell_batch physical rise/decay relations are only implemented for ISM (k = 0)");
    }
    return tess_batch(t, thetas, 7, [&](const double *x){
      const double tinj = std::pow(10.0, x[4]);
      const double tend = tinj + std::pow(10.0, x[5]);
      const double a1 = shell_rise_a1(x[2], thin);
      return [f1 = fwd(x[0], x[1], k, x[2]),
              f2 = rev(x[3], x[5], k, x[2], a1, thin),
              f3 = inj(tinj, tend, k, x[6], x[2]), tinj]
             (double ts){ return f1(ts)*f3(ts) + f2(ts - tinj); };
    });
  }
}

void register_injection(py::module_ &m){
  m.def("injection", &injection_model, "t"_a, "k"_a, "logF0"_a, "logtb"_a,
        "p"_a, "logF0rev"_a, "logdeltatbrev"_a, "a1"_a,
        "logtinj"_a, "logdeltatinj"_a,
        "eta"_a,
        "Compute model flux at times t");
  m.def("injection_batch", &injection_batch, "t"_a, "k"_a, "logF0"_a, "logtb"_a, "p"_a, "thetas"_a,
        "injection() for each row of thetas, threaded");
  m.def("injection_joint_batch", &injection_joint_batch, "t"_a, "k"_a, "thetas"_a,
        "joint 9-param injection() for each row of thetas, threaded");
  m.def("injection_shell", &injection_shell, "t"_a, "k"_a, "logF0"_a, "logtb"_a,
        "p"_a, "logF0rev"_a, "logtinj"_a, "logdt"_a, "eta"_a, "thin"_a = false,
        "Tied 7-param thick- or thin-shell ISM injection model");
  m.def("injection_shell_batch", &injection_shell_batch, "t"_a, "k"_a, "thetas"_a, "thin"_a = false,
        "Tied 7-param thick- or thin-shell ISM injection model, threaded");
}
