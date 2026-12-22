import numpy as np
import emcee
from astropy.time import Time
import lcmodel
from jitter import fit_jitter
from plotting import save_corner, save_lightcurve
import argparse

CADENCE = 200.0/60.0/60.0/24.0
TRIGGER = Time("2026-02-07 05:42:33.65").jd - 2457000
FORWARDSTOP = 0.02 
FULLSTOP = 1
K = 0
# cadence in 200 seconds, 99% efficiency, 80% retained after cosmic ray mitigation
TOT_CTS_TO_JY = (1/(200*0.99*0.8))*(2416*10**(-8.176))

# MASTER early optical point (plot overlay only, not fitted)
MASTER_OBS = Time("2026-02-07 05:46:04.3")
T_MASTER = MASTER_OBS.jd - 2457000 - TRIGGER
F_MASTER = 3276.0 * 10**(-0.4 * 17.3)
EF_MASTER = F_MASTER * 0.30
MASTER = (T_MASTER, F_MASTER, EF_MASTER)

PRIOR_FS = {
    'logF0':   (1.0, 5.0),
    'logTb':   (-2.523, -1.699),  # 3–30 min, matching the original P1 range
    'p':   (1.5, 3),
}

PRIOR_INJ = {
    'logF0rev': (np.log10(1), np.log10(1e5)),
    'logdeltatbrev': (np.log10(0.005),np.log10(0.06)),
    'a1': (-4, 0),
    'logtinj': (np.log10(0.015), np.log10(0.03)),
    'logdeltatinj': (np.log10(0.001), np.log10(0.02)),
    'eta': (0,3-K),
}

PRIOR_INT = {
    'tref': (0.0, 0.05),
    'tb1': (0.012, 0.05),
    'tb2': (0.035, 0.08),
    'logFb1': (-3, 3),
    'alpha1': (0, 10),
    'alpha3': (-3, -0.5),
}

# Cosmetic only -- corner-plot display labels, keyed by the same names as
# PRIOR_FS/PRIOR_INJ/PRIOR_INT above but kept separate so plotting never touches fitting.
LATEX_LABELS = {
    'logF0': r'$\log_{10} F_0$',
    'logTb': r'$\log_{10} t_b$',
    'p': r'$p$',
    'logF0rev': r'$\log_{10} F_{0,\rm rev}$',
    'logdeltatbrev': r'$\log_{10} \Delta t_{b,\rm rev}$',
    'a1': r'$\alpha_1$',
    'logtinj': r'$\log_{10} t_{\rm inj}$',
    'logdeltatinj': r'$\log_{10} \Delta t_{\rm inj}$',
    'eta': r'$\eta$',
    'tref': r'$t_{\rm ref}$',
    'tb1': r'$t_{b1}$',
    'tb2': r'$t_{b2}$',
    'logFb1': r'$\log_{10} F_{b1}$',
    'alpha1': r'$\alpha_1$',
    'alpha3': r'$\alpha_3$',
}

theta0_FS = np.array([np.log10(1e2), np.log10(0.01), 2.2])
theta0_INJ = np.array([np.log10(1e3), np.log10(0.02), -1.5,
                       np.log10(0.02), np.log10(0.01), 0.5 * (3 - K)])
theta0_INT = np.array([0.025, 0.035, 0.046, np.log10(40), 3.0, -2.0])

def fs_model(t, theta):
    return lcmodel.forwardshock(t, K, *theta)

def fs_batch(t, thetas):
    return lcmodel.forwardshock_batch(t, K, thetas)

class Fit:
    def __init__(self, names, priors, model, batch_model, t, y, yerr, constraint=None):
        self.names = names
        self.priors = priors
        self.constraint = constraint
        self.model = model
        self.batch_model = batch_model  # model for a 2-D array of thetas, threaded in C++
        self.t = t
        self.y = y 
        self.yerr = yerr
    def log_likelihood(self, theta):
        model = self.model(self.t, theta)
        if not np.all(np.isfinite(model)):
            return -np.inf
        sigma2 = self.yerr**2
        return -0.5 * np.sum((self.y - model)**2 / sigma2)
    def log_prior(self, theta):
        for v, (low, hi) in zip(theta, self.priors.values()):
            if not (low <= v <= hi):
                return -np.inf
        if self.constraint and not self.constraint(theta):
            return -np.inf
        return 0.0
    def log_probability(self, theta):
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta)
    def log_probability_batch(self, thetas):
        lp = np.array([self.log_prior(theta) for theta in thetas])
        ok = np.isfinite(lp)
        out = np.full(len(thetas), -np.inf)
        if np.any(ok):
            models = self.batch_model(self.t, thetas[ok])
            loglike = -0.5 * np.sum((self.y - models)**2 / self.yerr**2, axis=1)
            out[ok] = np.where(np.all(np.isfinite(models), axis=1), lp[ok] + loglike, -np.inf)
        return out
    def run(self, theta0, nwalkers=32, nburn=1000, nsteps=30_000):
        self.theta0 = np.asarray(theta0, dtype=float)
        if not np.isfinite(self.log_prior(self.theta0)):
            raise ValueError("theta0 is outside the prior or violates constraint")
        ndim = len(self.theta0)
        pos = np.empty((nwalkers, ndim), dtype=float)
        for i in range(nwalkers):
            for _ in range(1000):
                cand = self.theta0 + 1e-3 * np.random.randn(ndim)
                if np.isfinite(self.log_prior(cand)):
                    pos[i] = cand
                    break
            else:
                raise RuntimeError(f"Could not initialize walker {i} within prior/constraint")
        self.sampler = emcee.EnsembleSampler(nwalkers, ndim, self.log_probability_batch,
                                             vectorize=True)
        state = self.sampler.run_mcmc(pos, nburn, progress=True)
        self.sampler.reset()
        self.sampler.run_mcmc(state, nsteps, progress=True)
        return 0
    def samples(self, discard=100, thin=15):
        flat_samples = self.sampler.get_chain(discard=discard, thin=thin, flat=True)
        return flat_samples
    def bestfit(self):
        flat_chain = self.sampler.get_chain(flat=True)
        flat_lp = self.sampler.get_log_prob(flat=True)
        finite = np.isfinite(flat_lp)
        if not np.any(finite):
            raise RuntimeError("No finite log-probability samples in chain")
        return flat_chain[finite][np.argmax(flat_lp[finite])]
    def summary(self):
        bfparams = self.bestfit()
        for i, name in enumerate(self.names):
            print(name, bfparams[i])
        return 0 
         
def get_preburst_fluxoff(f_i, stat_i, jitter):
    w_i = (1 / (stat_i**2 + jitter**2))
    return np.average(f_i, weights=w_i)
   
def print_red_chi2(data, model, err, dof):
    chi2_r = (1/dof) * np.sum((data - model)**2 / (err**2))
    print("Red. Chi2:", chi2_r)
    return chi2_r

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, help="make the run reproducible")
    args = parser.parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)  # emcee takes its random state from numpy's
    steps_fs = dict(nburn=500, nsteps=1000) if args.quick else {}
    steps_joint = (dict(nwalkers=48, nburn=500, nsteps=1000) if args.quick
                   else dict(nwalkers=48, nburn=3000, nsteps=60_000))

    data = np.loadtxt("lc_GRB260207A_cand41148_geo")
    tbins = data[:,0] - TRIGGER
    tends = tbins + CADENCE

    # Pre-trigger, get jitter 
    subtbins = tbins[(tbins > -0.5) & (tends < 0)]
    ydata = -data[:,1][(tbins >-0.5) & (tends < 0 )]
    yerr = data[:,2][(tbins > -0.5) & (tends < 0)]
    
    jitter = fit_jitter(ydata, yerr)
    flux_offset = get_preburst_fluxoff(ydata, yerr, jitter)

    # All post-trigger data, for plotting
    t_post = tbins[tends > 0]
    y_post = -data[:,1][tends > 0] - flux_offset
    yerr_post = np.sqrt(data[:,2][tends > 0]**2 + jitter**2)

    # forward shock
    subtbins = tbins[(tends > 0) & (tbins < FORWARDSTOP)]
    ydata = -data[:,1][(tends >0) & (tbins < FORWARDSTOP)] - flux_offset
    yerr = np.sqrt(data[:,2][(tends > 0) & (tbins < FORWARDSTOP)]**2 + jitter**2)
    fsfitter = Fit(list(PRIOR_FS.keys()), PRIOR_FS, fs_model, fs_batch, subtbins, ydata, yerr)
    fsfitter.run(theta0_FS, **steps_fs)
    flat_samples = fsfitter.samples()
    bestfit = fsfitter.bestfit()
    
    chi2_r = print_red_chi2(ydata, fs_model(subtbins, bestfit), yerr, len(ydata)-len(bestfit))

    save_corner("FScorner.png", flat_samples, [LATEX_LABELS[n] for n in fsfitter.names])
    save_lightcurve("FSlightcurve.png", t_post, y_post, yerr_post, t_post < FORWARDSTOP,
                    fs_model, bestfit, flat_samples, chi2_r,
                    title='Forward shock only', color='royalblue',
                    cadence=CADENCE, to_jy=TOT_CTS_TO_JY, master=MASTER)

    # full evolution: joint forward shock + energy injection + reverse shock (9 parameters)
    bestfwd = bestfit
    prior_inj_joint = {**PRIOR_FS, **PRIOR_INJ}
    def inj_model(t, theta):
        return lcmodel.injection(t, K, *theta)
    def inj_batch(t, thetas):
        return lcmodel.injection_joint_batch(t, K, thetas)
    def inj_times_ordered(theta):
        # Injection starts after the forward-shock deceleration peak: logTb < logtinj
        return theta[1] < theta[6]
    subtbins = tbins[(tends > 0) & (tbins < FULLSTOP)]
    ydata = -data[:,1][(tends >0) & (tbins < FULLSTOP)] - flux_offset
    yerr = np.sqrt(data[:,2][(tends > 0) & (tbins < FULLSTOP)]**2 + jitter**2)
    injfitter = Fit(list(prior_inj_joint.keys()), prior_inj_joint, inj_model, inj_batch,
                    subtbins, ydata, yerr, constraint=inj_times_ordered)
    injfitter.run(np.concatenate([bestfwd, theta0_INJ]), **steps_joint)
    flat_samples = injfitter.samples()
    bestfit = injfitter.bestfit()
    
    chi2_r = print_red_chi2(ydata, inj_model(subtbins, bestfit), yerr, len(ydata)-len(bestfit))

    # A log flux of -50 switches a component off
    OFF = -50.0
    components = [
        ('Unrefreshed FS', lambda t: fs_model(t, bestfit[:3]), '--', 'dimgray'),
        ('Refreshed FS', lambda t: lcmodel.injection(t, K, *bestfit[:3], OFF, *bestfit[4:]), '--', 'darkorange'),
        ('Reverse shock', lambda t: lcmodel.injection(t, K, OFF, *bestfit[1:]), ':', 'crimson'),
    ]
    tinj = 10**bestfit[injfitter.names.index('logtinj')]

    save_corner("injcorner.png", flat_samples, [LATEX_LABELS[n] for n in injfitter.names])
    save_lightcurve("injlightcurve.png", t_post, y_post, yerr_post, t_post < FULLSTOP,
                    inj_model, bestfit, flat_samples, chi2_r,
                    title='Forward shock with energy injection and reverse shock', color='navy',
                    cadence=CADENCE, to_jy=TOT_CTS_TO_JY, master=MASTER,
                    components=components, vlines=[(tinj, r'$t_{\rm inj}$')])

    # joint forward shock + internal flare (9 parameters), fit to the same data
    prior_int_joint = {**PRIOR_FS, **PRIOR_INT}
    def int_model(t, theta):
        return lcmodel.internal(t, K, *theta)
    def int_batch(t, thetas):
        return lcmodel.internal_joint_batch(t, K, thetas)
    def int_times_ordered(theta):
        logtb = theta[1]
        tref, tb1, tb2 = theta[3], theta[4], theta[5]
        return 10**logtb < tb1 and tref < tb1 < tb2
    intfitter = Fit(list(prior_int_joint.keys()), prior_int_joint, int_model, int_batch,
                    subtbins, ydata, yerr, constraint=int_times_ordered)
    intfitter.run(np.concatenate([bestfwd, theta0_INT]), **steps_joint)
    flat_samples = intfitter.samples()
    bestfit = intfitter.bestfit()

    chi2_r = print_red_chi2(ydata, int_model(subtbins, bestfit), yerr, len(ydata)-len(bestfit))

    components = [
        ('Forward shock', lambda t: fs_model(t, bestfit[:3]), '--', 'dimgray'),
        ('Internal flare', lambda t: lcmodel.internal(t, K, OFF, *bestfit[1:]), ':', 'crimson'),
    ]
    tref, tb2 = bestfit[3], bestfit[5]

    save_corner("intcorner.png", flat_samples, [LATEX_LABELS[n] for n in intfitter.names])
    save_lightcurve("intlightcurve.png", t_post, y_post, yerr_post, t_post < FULLSTOP,
                    int_model, bestfit, flat_samples, chi2_r,
                    title='Forward shock with internal flare', color='navy',
                    cadence=CADENCE, to_jy=TOT_CTS_TO_JY, master=MASTER,
                    components=components,
                    vlines=[(tref, r'$t_{\rm ref}$'), (tb2, r'$t_{b2}$')])
