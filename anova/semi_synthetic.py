"""Original train-fitted transformations and semi-synthetic random streams."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from scipy.stats import qmc
from .dgp_support import parity_factor, sign_probabilities
from .synthetic import V6FormalDGPConfig, true_mean, true_surface
DATASETS = ('ihdp','news','mimic')
DATASET_IDS = {'ihdp':1103,'news':2207,'mimic':3301}

def profile_sizes(config, n_rows):
    return n_rows - 256, 256, 512

@dataclass(frozen=True)
class V6SemiSyntheticConfig:
    dataset: str
    profile: str = 'formal'
    seed: int = 0
    t_dim: int = 5
    rho: float = 0.7
    alpha_adj: float = 1.0
    alpha_nonadj: float = 0.0
    noise_std: float = 0.5

    def validate(self) -> None:
        if self.dataset not in DATASETS:
            raise ValueError(f'dataset must be one of {DATASETS}')
        if self.profile != 'formal':
            raise ValueError('This release uses the formal profile')
        if self.t_dim != 5 or float(self.rho) != 0.7:
            raise ValueError('the registered semi-synthetic design fixes k=5 and rho=0.7')
        if float(self.alpha_adj) != 1.0 or float(self.alpha_nonadj) != 0.0:
            raise ValueError('the registered semi-synthetic design fixes (alpha_adj,alpha_nonadj)=(1,0)')
        if float(self.noise_std) != 0.5:
            raise ValueError('the registered semi-synthetic design fixes noise_std=0.5')

def raw_data_path(dataset: str, data_root: Path) -> Path:
    paths = {'ihdp': data_root / 'IHDP' / 'ihdp.csv', 'news': data_root / 'NEWS' / 'news_pp.npy', 'mimic': data_root / 'mimic' / 'df_mimic_x.pkl'}
    if dataset not in paths:
        raise ValueError(f'unknown dataset: {dataset}')
    return paths[dataset]

def load_real_covariates(dataset: str, data_root: Path) -> Tuple[np.ndarray, Tuple[str, ...]]:
    path = raw_data_path(dataset, data_root)
    if not path.is_file():
        raise FileNotFoundError(f'Required covariate file: {path}; see README.md')
    if dataset == 'ihdp':
        frame = pd.read_csv(path).drop(columns=['Unnamed: 0', 'treat'], errors='ignore')
        value = frame.to_numpy(dtype=float)
        columns = tuple((str(column) for column in frame.columns))
    elif dataset == 'news':
        value = np.asarray(np.load(path), dtype=float)
        columns = tuple((f'news_{index}' for index in range(value.shape[1])))
    elif dataset == 'mimic':
        frame = pd.read_pickle(path)
        value = frame.to_numpy(dtype=float)
        columns = tuple((str(column) for column in frame.columns))
    else:
        raise ValueError(f'unknown dataset: {dataset}')
    if value.ndim != 2 or len(value) <= 256 or value.shape[1] < 3:
        raise ValueError(f'invalid {dataset} feature matrix: {value.shape}')
    if not np.all(np.isfinite(value)):
        raise ValueError(f'{dataset} features contain NaN or Inf')
    return (value, columns)

def _split_indices(config: V6SemiSyntheticConfig, n_rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    (n_train, n_test, _) = profile_sizes(config, n_rows)
    rng = np.random.default_rng(np.random.SeedSequence([DATASET_IDS[config.dataset], int(config.seed), 6101]))
    order = rng.permutation(n_rows)
    test = order[:n_test]
    train = order[n_test:n_test + n_train]
    unused = order[n_test + n_train:]
    if len(set(train).intersection(set(test))):
        raise RuntimeError('train/test split overlap')
    return (train, test, unused)

def _scale_train_test(train: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lower = np.min(train, axis=0)
    upper = np.max(train, axis=0)
    span = upper - lower
    variable = span > 1e-12
    train_scaled = np.zeros_like(train, dtype=float)
    test_unclipped = np.zeros_like(test, dtype=float)
    train_scaled[:, variable] = 2.0 * (train[:, variable] - lower[variable]) / span[variable] - 1.0
    test_unclipped[:, variable] = 2.0 * (test[:, variable] - lower[variable]) / span[variable] - 1.0
    test_scaled = np.clip(test_unclipped, -1.0, 1.0)
    return train_scaled, test_scaled

def _midrank_fit_transform(train_score: np.ndarray, test_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    (unique, counts) = np.unique(np.asarray(train_score, dtype=float), return_counts=True)
    if len(unique) < 2:
        raise ValueError('a role projection is constant on the training split')
    left = np.cumsum(counts) - counts
    midpoint = (left + 0.5 * counts) / float(len(train_score))
    mapped = 2.0 * midpoint - 1.0
    train_role = np.interp(train_score, unique, mapped)
    test_role = np.interp(test_score, unique, mapped, left=mapped[0], right=mapped[-1])
    return train_role, test_role

def transform_features(train: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    train_scaled, test_scaled = _scale_train_test(train, test)
    groups = tuple((np.asarray(group, dtype=int) for group in np.array_split(np.arange(train.shape[1]), 3)))
    roles_train, roles_test = [], []
    for group in groups:
        if len(group) == 0:
            raise ValueError('feature role group is empty')
        tr, te = _midrank_fit_transform(np.mean(train_scaled[:, group], axis=1), np.mean(test_scaled[:, group], axis=1))
        roles_train.append(tr)
        roles_test.append(te)
    role_train = np.column_stack(roles_train)
    role_test = np.column_stack(roles_test)
    if np.any(np.ptp(role_train, axis=0) <= 0.0):
        raise ValueError('role variables must be nondegenerate')
    x_train = np.column_stack((role_train, train_scaled))
    x_test = np.column_stack((role_test, test_scaled))
    return x_train, x_test

def _formal_config(config: V6SemiSyntheticConfig, x_dim: int, n_train: int, n_test: int, n_eval: int) -> V6FormalDGPConfig:
    return V6FormalDGPConfig(n_samples=int(n_train), n_test=int(n_test), n_eval_points=int(n_eval), x_dim=int(x_dim), t_dim=5, rho=0.7, alpha_adj=1.0, alpha_nonadj=0.0, noise_std=0.5, seed=int(config.seed))

def _sample_treatment(rng: np.random.Generator, x: np.ndarray, dgp: V6FormalDGPConfig) -> np.ndarray:
    probabilities = sign_probabilities(x, dgp.t_dim, dgp.rho)
    free = np.where(rng.random(probabilities.shape) < probabilities, 1.0, -1.0)
    signs = np.empty((len(x), dgp.t_dim), dtype=float)
    signs[:, :-1] = free
    signs[:, -1] = parity_factor(x) * np.prod(free, axis=1)
    return 0.5 + signs * rng.uniform(0.0, 0.5, size=signs.shape)


def generate_v6_semi_synthetic_dataset(config, data_root):
    config.validate()
    raw, _ = load_real_covariates(config.dataset, data_root)
    training, testing, _ = _split_indices(config, len(raw))
    X, X_test = transform_features(raw[training], raw[testing])
    n, n_test, n_eval = profile_sizes(config, len(raw))
    dgp = _formal_config(config, X.shape[1], n, n_test, n_eval)
    streams = np.random.SeedSequence([DATASET_IDS[config.dataset], int(config.seed), 6203]).spawn(3)
    tr, nr, sr = (np.random.default_rng(s) for s in streams)
    T = _sample_treatment(tr, X, dgp)
    mu = true_mean(X, T, dgp)
    y = mu + nr.normal(0., dgp.noise_std, size=len(X))
    sobol_seed = int(sr.integers(0, 2**31 - 1))
    T_eval = qmc.Sobol(d=5, scramble=True, seed=sobol_seed).random_base2(int(np.log2(n_eval)))
    return dict(train=dict(X=X,T=T,y=y),
        test=dict(X=X_test,T_eval=T_eval,mu_surface=true_surface(X_test,T_eval,dgp)))
