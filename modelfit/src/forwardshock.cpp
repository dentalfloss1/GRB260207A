#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>


namespace py = pybind11;
using namespace pybind11::literals;

namespace {

  // Constants that never change
  constexpr double LN10  = 2.302585092994046;
  constexpr double LN2   = 0.6931471805599453;
  constexpr double S     = 0.02;
  constexpr double INV_S = 1.0 / S;
  constexpr double SUB_DT = 2.0 / 86400.0;                        // 2 s in days
  constexpr int N_BLOCK = 10;
  constexpr int BLOCK_LEN = 10;

  struct SBPL {
    double lnF0, lntb, a1, c;
    SBPL(double logF0, double logtb, double k, double p) {
      const double a2   = (12*p - 12 - 3*p*k + 5*k) / (4.0 * (4.0 - k));

      lnF0 = logF0 * LN10;
      lntb = logtb * LN10;
      a1   = -(2.0 - k) / (4.0 - k);
      c    = (a2 - a1) * S;

    }
    double operator()(double t) const {
      if (t <= 0.0) return 0.0;
      double lx = std::log(t) - lntb;
      double u  = lx * INV_S;
      double sp = std::fmax(u, 0.0) + std::log1p(std::exp(-std::fabs(u)));  // ln(1+e^u)

      return std::exp(lnF0 - a1 * lx - c * (sp - LN2));
    }
  };

  // forcecast + c_style: any float/int array or list gets converted to a contiguous double array
  using darray = py::array_t<double, py::array::c_style | py::array::forcecast>;

  py::array_t<double> forwardshock_model(darray t, double k, double logF0, double logtb, double p){
    if (k < 0.0 || k > 2.0) {
      throw std::invalid_argument("Medium profile index k must be between 0 and 2");
    }
    auto tin = t.unchecked<1>();   //throws if t is not 1-D
    const py::ssize_t n = tin.shape(0);

    py::array_t<double> out(n);
    auto o = out.mutable_unchecked<1>();

    SBPL f(logF0, logtb, k, p);

    for (py::ssize_t i=0; i<n; ++i){
      const double t_start = tin(i);
      double total = 0.0;
      // Replicates TESS's cosmic ray mitigation
      for (int b=0; b<N_BLOCK; ++b){
        double sum = 0.0, lo = INFINITY, hi = -INFINITY;
        for (int s=0; s<BLOCK_LEN; ++s){
          const double ts = t_start + (b*BLOCK_LEN + s + 0.5)*SUB_DT;
          const double fl = f(ts);
          sum += fl;
          lo = std::fmin(lo, fl);
          hi = std::fmax(hi, fl);
        }
        total += sum - lo - hi;
      }
      o(i) = total;
    }
    return out;
  }
}

void register_forwardshock(py::module_ &m){
  m.def("forwardshock", &forwardshock_model, "t"_a, "k"_a, "logF0"_a, "logtb"_a, "p"_a,
        "Compute model flux at times t");
}

    
