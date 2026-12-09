"""Stress: biased independent half-cells and the original cosine outcome."""
from __future__ import annotations
import numpy as np
from scipy.stats import qmc
from .synthetic import V6FormalDGPConfig, true_mean, true_surface
def assignment_strength(x, severity):
    x = np.atleast_2d(x)
    return float(severity) * (0.9 + 0.1 * x[:, 0])


def generate(severity, seed, n=1000, n_test=256, n_eval_points=512, k=5):
    if not 0 <= severity < 1 or n_eval_points <= 0 or n_eval_points & (n_eval_points-1):
        raise ValueError('Severity must be in [0,1); evaluation size must be a power of two')
    xr, xt, tr, nr, sr = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5))
    X = xr.uniform(-1, 1, size=(n, 10))
    X_test = xt.uniform(-1, 1, size=(n_test, 10))
    p = .5 + .5 * assignment_strength(X, severity)
    signs = np.where(tr.random((n, k)) < p[:, None], 1., -1.)
    T = .5 + signs * tr.uniform(0, .5, size=(n, k))
    cfg = V6FormalDGPConfig(n_samples=n, n_test=n_test, n_eval_points=n_eval_points,
        t_dim=k, rho=severity, alpha_adj=1., alpha_nonadj=0., noise_std=.5, seed=seed)
    mu = true_mean(X, T, cfg)
    y = mu + nr.normal(0., .5, size=n)
    sobol_seed = int(sr.integers(0, 2**31 - 1))
    T_eval = qmc.Sobol(d=k, scramble=True, seed=sobol_seed).random_base2(int(np.log2(n_eval_points)))
    return dict(train=dict(X=X,T=T,y=y),
        test=dict(X=X_test,T_eval=T_eval,mu_surface=true_surface(X_test,T_eval,cfg)))
