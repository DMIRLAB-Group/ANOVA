"""Original parity-constrained synthetic data; full-domain evaluation."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.stats import qmc
from .dgp_support import adjacent_pairs, assignment_scores, cell_centered_basis, parity_factor, sign_probabilities
Block = Tuple[int, ...]
@dataclass(frozen=True)
class V6FormalDGPConfig:
    n_samples: int = 1000
    n_test: int = 256
    n_eval_points: int = 512
    x_dim: int = 10
    t_dim: int = 5
    rho: float = 0.7
    alpha_adj: float = 1.0
    alpha_nonadj: float = 0.0
    noise_std: float = 0.5
    seed: int = 0

    def validate(self) -> None:
        if self.n_samples <= 0 or self.n_test <= 0:
            raise ValueError('n_samples and n_test must be positive')
        if self.x_dim < 3 or self.t_dim < 3:
            raise ValueError('x_dim and t_dim must both be at least three')
        if self.n_eval_points <= 0 or self.n_eval_points & self.n_eval_points - 1:
            raise ValueError('n_eval_points must be a positive power of two')
        if not 0.0 <= float(self.rho) < 1.0:
            raise ValueError('rho must lie in [0,1)')
        if self.alpha_adj < 0.0 or self.alpha_nonadj < 0.0 or self.noise_std < 0.0:
            raise ValueError('interaction strengths and noise_std must be nonnegative')

def nonadjacent_pairs(t_dim: int) -> Tuple[Block, ...]:
    return tuple(((j, ell) for j in range(int(t_dim)) for ell in range(j + 2, int(t_dim))))

def _sample_treatment(rng: np.random.Generator, x: np.ndarray, config: V6FormalDGPConfig) -> np.ndarray:
    probabilities = sign_probabilities(x, config.t_dim, config.rho)
    free = np.where(rng.random(probabilities.shape) < probabilities, 1.0, -1.0)
    signs = np.empty((len(x), config.t_dim), dtype=float)
    signs[:, :-1] = free
    signs[:, -1] = parity_factor(x) * np.prod(free, axis=1)
    radii = rng.uniform(0.0, 0.5, size=signs.shape)
    return 0.5 + signs * radii

def _baseline(x: np.ndarray) -> np.ndarray:
    return 0.5 * x[:, 0] + 0.25 * (x[:, 1] ** 2 - 1.0 / 3.0) + 0.25 * np.sin(np.pi * x[:, 2])

def outcome_components(x: np.ndarray, t: np.ndarray, config: V6FormalDGPConfig) -> Dict[str, np.ndarray]:
    (x, t) = (np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    if x.ndim == 1:
        x = x[None, :]
    if t.ndim == 1:
        t = t[None, :]
    if len(x) != len(t) or t.shape[1] != config.t_dim:
        raise ValueError('outcome_components requires aligned X/T rows')
    h = cell_centered_basis(t)
    scores = assignment_scores(x, config.t_dim)
    main = np.zeros(len(x), dtype=float)
    for j in range(config.t_dim):
        coefficient = 1.0 + 0.25 * (scores[:, j] if j < config.t_dim - 1 else x[:, 2])
        main += coefficient * h[:, j]
    main /= np.sqrt(float(config.t_dim))
    adjacent = np.zeros(len(x), dtype=float)
    adj = adjacent_pairs(config.t_dim)
    for (j, ell) in adj:
        coefficient = 1.0 + 0.125 * (x[:, 0] + (-1.0 if j % 2 == 0 else 1.0) * x[:, 1])
        adjacent += coefficient * h[:, j] * h[:, ell]
    adjacent *= float(config.alpha_adj) / np.sqrt(float(len(adj)))
    nonadjacent = np.zeros(len(x), dtype=float)
    nonadj = nonadjacent_pairs(config.t_dim)
    for (j, ell) in nonadj:
        coefficient = 1.0 + 0.1 * (x[:, 0] + (-1.0 if (j + ell) % 2 == 0 else 1.0) * x[:, 1])
        nonadjacent += coefficient * h[:, j] * h[:, ell]
    if nonadj:
        nonadjacent *= float(config.alpha_nonadj) / np.sqrt(float(len(nonadj)))
    return {'baseline': _baseline(x), 'main': main, 'adjacent': adjacent, 'nonadjacent': nonadjacent}

def true_mean(x: np.ndarray, t: np.ndarray, config: V6FormalDGPConfig) -> np.ndarray:
    return sum(outcome_components(x, t, config).values())

def true_surface(x: np.ndarray, t_eval: np.ndarray, config: V6FormalDGPConfig, batch_size: int=20000) -> np.ndarray:
    (x, t_eval) = (np.asarray(x, dtype=float), np.asarray(t_eval, dtype=float))
    if x.ndim == 1:
        x = x[None, :]
    if t_eval.ndim == 1:
        t_eval = t_eval[None, :]
    output = np.empty((len(x), len(t_eval)), dtype=float)
    total = len(x) * len(t_eval)
    for start in range(0, total, int(batch_size)):
        end = min(start + int(batch_size), total)
        flat = np.arange(start, end, dtype=int)
        (rows, columns) = (flat // len(t_eval), flat % len(t_eval))
        output[rows, columns] = true_mean(x[rows], t_eval[columns], config)
    return output


def generate_v6_formal_dataset(config):
    config.validate()
    streams = np.random.SeedSequence(config.seed).spawn(5)
    xr, xt, tr, nr, sr = (np.random.default_rng(s) for s in streams)
    X = xr.uniform(-1., 1., size=(config.n_samples, config.x_dim))
    X_test = xt.uniform(-1., 1., size=(config.n_test, config.x_dim))
    T = _sample_treatment(tr, X, config)
    mu = true_mean(X, T, config)
    y = mu + nr.normal(0., config.noise_std, size=config.n_samples)
    sobol_seed = int(sr.integers(0, 2**31 - 1))
    T_eval = qmc.Sobol(d=config.t_dim, scramble=True, seed=sobol_seed).random_base2(int(np.log2(config.n_eval_points)))
    return dict(train=dict(X=X,T=T,y=y),
        test=dict(X=X_test,T_eval=T_eval,mu_surface=true_surface(X_test,T_eval,config)))
