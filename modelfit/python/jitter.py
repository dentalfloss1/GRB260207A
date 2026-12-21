from scipy.optimize import brentq
import numpy as np


def chi2_red(jitter, f_i, stat_i, dof):
    w_i = 1.0 / (stat_i**2 + jitter**2)
    f_avg = np.average(f_i, weights=w_i)
    return (1.0 / dof) * np.sum((f_i - f_avg)**2 / (stat_i**2 + jitter**2))


def fit_jitter(ydata, yerr):
    dof = len(ydata) - 1
    if chi2_red(0.0, ydata, yerr, dof) <= 1.0:
        return 0.0
    g = lambda j: 1.0 - chi2_red(j, ydata, yerr, dof)
    b = max(5.0 * float(np.std(ydata)), float(np.median(yerr)), 1e-12)
    while g(0.0) * g(b) > 0:
        b *= 2.0
    return brentq(g, 0.0, b)
