"""Blockwise DR estimator used in the paper, with fixed-parameter fitting."""
from __future__ import annotations
import itertools
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np
from sklearn.model_selection import KFold
from .learners import make_regressor, make_density_model, gaussian_product_kernel, GaussianLocationScaleBlockDensity
Block = Tuple[int, ...]
ArrayLike = np.ndarray
GRID_MODES = ('domain', 'observed_quantile')

def powerset(iterable: Sequence[int]) -> List[Block]:
    items = list(iterable)
    out: List[Block] = []
    for r in range(len(items) + 1):
        out.extend((tuple(c) for c in itertools.combinations(items, r)))
    return out

def strict_subblocks(block: Block) -> List[Block]:
    return [b for b in powerset(block) if b != block]

def closure_of_family(family: Iterable[Block]) -> List[Block]:
    out = set([()])
    for block in family:
        for sub in powerset(block):
            out.add(tuple(sorted(sub)))
    return sorted(out, key=lambda b: (len(b), b))

def normalize_family(family: Union[str, Iterable[Iterable[int]]], k: int) -> List[Block]:
    if isinstance(family, str):
        fam = family.lower()
        if fam in {'main', 'main_effects', 'main-effects'}:
            blocks = [()] + [(j,) for j in range(k)]
        elif fam in {'adjacent', 'adjacent_pairs', 'adjacent-pairs'}:
            blocks = [()] + [(j,) for j in range(k)] + [(j, j + 1) for j in range(k - 1)]
        elif fam in {'all_pairs', 'pairwise', 'pairs'}:
            blocks = [()] + [(j,) for j in range(k)] + [tuple(c) for c in itertools.combinations(range(k), 2)]
        elif fam in {'full', 'saturated'}:
            blocks = powerset(range(k))
        else:
            raise ValueError(f'Unknown family spec: {family}')
    else:
        blocks = [tuple(sorted((int(j) for j in block))) for block in family]
        blocks.append(())
    return sorted(set(blocks), key=lambda b: (len(b), b))

def cartesian_grid(arrays: Sequence[np.ndarray]) -> np.ndarray:
    if len(arrays) == 0:
        return np.zeros((1, 0), dtype=float)
    mesh = np.meshgrid(*arrays, indexing='ij')
    stacked = np.stack(mesh, axis=-1)
    return stacked.reshape(-1, len(arrays))

def _key(x: np.ndarray, decimals: int=12) -> Tuple[float, ...]:
    if x.size == 0:
        return ()
    return tuple(np.round(np.asarray(x, dtype=float), decimals=decimals).tolist())

def trapezoid_weights_1d(nodes: np.ndarray) -> np.ndarray:
    nodes = np.asarray(nodes, dtype=float)
    if nodes.ndim != 1:
        raise ValueError('nodes must be 1D')
    if nodes.size == 1:
        return np.ones(1, dtype=float)
    w = np.zeros_like(nodes)
    w[0] = 0.5 * (nodes[1] - nodes[0])
    w[-1] = 0.5 * (nodes[-1] - nodes[-2])
    for i in range(1, nodes.size - 1):
        w[i] = 0.5 * (nodes[i + 1] - nodes[i - 1])
    return w

def default_feature_map(block: Block, s_block: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(s_block, dtype=float), np.asarray(x, dtype=float)], axis=0)

class StructuredBlockDRNaturalTuning:

    def __init__(self, family: Union[str, Iterable[Iterable[int]]], bandwidth: float=0.5, n_folds: int=3, eval_grid_size: int=5, quad_grid_size: int=7, outcome_learner: Union[str, object, Callable[[], object]]='linear', density_learner: Union[str, object, Callable[[], object]]='linear', second_stage_learner: Union[str, object, Callable[[], object]]='linear', second_stage_learners: Optional[Dict[Block, Union[str, object, Callable[[], object]]]]=None, feature_map: Optional[Callable[[Block, np.ndarray, np.ndarray], np.ndarray]]=None, density_clip_min: float=1e-06, ipw_clip: Optional[float]=50.0, random_state: int=0):
        self.family_spec = family
        self.bandwidth = float(bandwidth)
        self.n_folds = int(n_folds)
        self.eval_grid_size = int(eval_grid_size)
        self.quad_grid_size = int(quad_grid_size)
        self.outcome_learner_spec = outcome_learner
        self.density_learner_spec = density_learner
        self.second_stage_learner_spec = second_stage_learner
        self.second_stage_learners = second_stage_learners or {}
        self.feature_map = feature_map or default_feature_map
        self.density_clip_min = float(density_clip_min)
        self.ipw_clip = ipw_clip
        self.random_state = int(random_state)

    def _initialize_family_and_grids(self, T: np.ndarray):
        T = np.asarray(T, dtype=float)
        k = T.shape[1]
        self.n_treatments_ = k
        self.family_ = normalize_family(self.family_spec, k)
        self.closure_ = closure_of_family(self.family_)
        self.coord_nodes_ = self._build_coordinate_nodes(T, grid_size=self.eval_grid_size, q_low=0.05, q_high=0.95)
        self.coord_weights_ = {j: trapezoid_weights_1d(nodes) for (j, nodes) in self.coord_nodes_.items()}
        self.block_grids_ = {block: self._block_grid_from_nodes(block, self.coord_nodes_) for block in self.closure_}
        self.quad_coord_nodes_ = self._build_coordinate_nodes(T, grid_size=self.quad_grid_size, q_low=0.02, q_high=0.98)
        self.quad_coord_weights_ = {j: trapezoid_weights_1d(nodes) for (j, nodes) in self.quad_coord_nodes_.items()}
        self.quad_block_grids_ = {block: self._block_grid_from_nodes(block, self.quad_coord_nodes_) for block in self.closure_}
        self.quad_block_weights_ = {block: self._block_quad_weights_from_nodes(block, self.quad_coord_weights_) for block in self.closure_}
        self.grid_index_ = {block: {_key(s): m for (m, s) in enumerate(grid)} for (block, grid) in self.block_grids_.items()}
        self.projection_maps_ = self._build_projection_maps()

    def compute_oof_proxy_terms(self, X: np.ndarray, T: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        T = np.asarray(T, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        (n, k) = T.shape
        if X.shape[0] != n or y.shape[0] != n:
            raise ValueError('X, T, y must have the same number of rows.')
        self.n_features_ = X.shape[1]
        self._initialize_family_and_grids(T)
        eta_plugin = {block: np.zeros((n, len(self.block_grids_[block])), dtype=float) for block in self.closure_}
        eta_resid_mult = {block: np.zeros((n, len(self.block_grids_[block])), dtype=float) for block in self.closure_}
        eta_raw_ipw = {block: np.zeros((n, len(self.block_grids_[block])), dtype=float) for block in self.closure_}
        kfold = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        for (fold_id, (train_idx, test_idx)) in enumerate(kfold.split(X)):
            fold_seed = self.random_state + 10000 * (fold_id + 1)
            (X_tr, T_tr, y_tr) = (X[train_idx], T[train_idx], y[train_idx])
            (X_te, T_te, y_te) = (X[test_idx], T[test_idx], y[test_idx])
            nuisance = {}
            for block in self.closure_:
                nuisance[block] = self._fit_block_nuisance(X_train=X_tr, T_train=T_tr, y_train=y_tr, block=block, seed=fold_seed + 100 * len(block) + sum(block) if len(block) > 0 else fold_seed)
            for block in self.closure_:
                if len(block) == 0:
                    eta_plugin[block][test_idx, 0] = y_te
                    eta_resid_mult[block][test_idx, 0] = 0.0
                    eta_raw_ipw[block][test_idx, 0] = 0.0
                    continue
                grid = self.block_grids_[block]
                block_nuisance = nuisance[block]
                mu_bar_model = block_nuisance['mu_bar_model']
                density_model = block_nuisance['density_model']
                T_block_te = T_te[:, list(block)]
                if T_block_te.ndim == 1:
                    T_block_te = T_block_te[:, None]
                mu_obs = self._predict_mu_bar(mu_bar_model, X_te, T_block_te)
                density = density_model.pdf(X_te, T_block_te)
                density = np.maximum(density, self.density_clip_min)
                kernel_obs = self._normalized_kernel(T_block_te, grid, block)
                m_bar = self._compute_smoothed_mu_bar(mu_bar_model=mu_bar_model, X=X_te, block=block)
                eta_plugin[block][test_idx, :] = m_bar
                eta_resid_mult[block][test_idx, :] = (y_te - mu_obs)[:, None]
                eta_raw_ipw[block][test_idx, :] = kernel_obs / density[:, None]
        return {'family': list(self.family_), 'closure': list(self.closure_), 'projection_maps': self.projection_maps_, 'eta_plugin': eta_plugin, 'eta_resid_mult': eta_resid_mult, 'eta_raw_ipw': eta_raw_ipw, 'block_grids': {block: self.block_grids_[block].copy() for block in self.closure_}}

    def predict_block(self, block: Block, s_block: np.ndarray, X: np.ndarray) -> np.ndarray:
        if block not in self.block_models_:
            raise KeyError(f'Block {block} is not in the active family.')
        s_block = np.asarray(s_block, dtype=float)
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        Z = np.vstack([self.feature_map(block, s_block, x) for x in X])
        return self.block_models_[block].predict(Z)

    def predict(self, T: np.ndarray, X: np.ndarray) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        X = np.asarray(X, dtype=float)
        if T.ndim == 1:
            T = T[None, :]
        if X.ndim == 1:
            X = X[None, :]
        if T.shape[0] != X.shape[0]:
            if T.shape[0] == 1:
                T = np.repeat(T, X.shape[0], axis=0)
            elif X.shape[0] == 1:
                X = np.repeat(X, T.shape[0], axis=0)
            else:
                raise ValueError('T and X must have compatible batch sizes.')
        pred = np.zeros(T.shape[0], dtype=float)
        for block in self.family_:
            model = self.block_models_[block]
            if len(block) == 0:
                Z = np.vstack([self.feature_map(block, np.zeros(0), x) for x in X])
            else:
                Z = np.vstack([self.feature_map(block, t[list(block)], x) for (t, x) in zip(T, X)])
            pred += model.predict(Z)
        return pred

    def predict_surface(self, X: np.ndarray, T_eval: np.ndarray, batch_size: int=20000) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        T_eval = np.asarray(T_eval, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        if T_eval.ndim == 1:
            T_eval = T_eval[None, :]
        if X.shape[1] != self.n_features_:
            raise ValueError(f'X has {X.shape[1]} features, but estimator was fit with {self.n_features_}.')
        if T_eval.shape[1] != self.n_treatments_:
            raise ValueError(f'T_eval has {T_eval.shape[1]} treatments, but estimator was fit with {self.n_treatments_}.')
        n_test = X.shape[0]
        m = T_eval.shape[0]
        mu_hat_surface = np.empty((n_test, m), dtype=float)
        total_pairs = n_test * m
        for start in range(0, total_pairs, batch_size):
            end = min(start + batch_size, total_pairs)
            flat_idx = np.arange(start, end, dtype=int)
            row_idx = flat_idx // m
            col_idx = flat_idx % m
            X_batch = X[row_idx]
            T_batch = T_eval[col_idx]
            pred_batch = self.predict(T=T_batch, X=X_batch)
            mu_hat_surface[row_idx, col_idx] = pred_batch
        return mu_hat_surface

    def _fit_block_nuisance(self, X_train: np.ndarray, T_train: np.ndarray, y_train: np.ndarray, block: Block, seed: int) -> Dict[str, object]:
        if len(block) == 0:
            model = make_regressor(self.outcome_learner_spec, random_state=seed, t_dim=0)
            model.fit(X_train, y_train)
            return {'mu_bar_model': model, 'density_model': None}
        T_block = T_train[:, list(block)]
        if T_block.ndim == 1:
            T_block = T_block[:, None]
        mu_bar_model = make_regressor(self.outcome_learner_spec, random_state=seed, t_dim=T_block.shape[1])
        design = np.hstack([T_block, X_train])
        mu_bar_model.fit(design, y_train)
        density_model = make_density_model(self.density_learner_spec, random_state=seed + 1)
        density_model.fit(X_train, T_block)
        return {'mu_bar_model': mu_bar_model, 'density_model': density_model}

    def _predict_mu_bar(self, mu_bar_model, X: np.ndarray, T_block: np.ndarray) -> np.ndarray:
        T_block = np.asarray(T_block, dtype=float)
        if T_block.ndim == 1:
            T_block = T_block[:, None]
        if T_block.shape[1] == 0:
            return np.asarray(mu_bar_model.predict(X), dtype=float)
        design = np.hstack([T_block, X])
        return np.asarray(mu_bar_model.predict(design), dtype=float)

    def _build_coordinate_nodes(self, T: np.ndarray, grid_size: int, q_low: float, q_high: float) -> Dict[int, np.ndarray]:
        q = np.linspace(q_low, q_high, grid_size)
        nodes = {}
        for j in range(T.shape[1]):
            vals = np.quantile(T[:, j], q)
            vals = np.unique(np.asarray(vals, dtype=float))
            if vals.size == 1:
                vals = np.array([vals[0]], dtype=float)
            nodes[j] = vals
        return nodes

    def _block_grid_from_nodes(self, block: Block, coord_nodes: Dict[int, np.ndarray]) -> np.ndarray:
        arrays = [coord_nodes[j] for j in block]
        return cartesian_grid(arrays)

    def _block_quad_weights_from_nodes(self, block: Block, coord_weights: Dict[int, np.ndarray]) -> np.ndarray:
        if len(block) == 0:
            return np.ones(1, dtype=float)
        one_d_weights = [coord_weights[j] for j in block]
        mesh = np.meshgrid(*one_d_weights, indexing='ij')
        w = np.prod(np.stack(mesh, axis=-1), axis=-1)
        return w.reshape(-1)

    def _block_grid(self, block: Block) -> np.ndarray:
        arrays = [self.coord_nodes_[j] for j in block]
        return cartesian_grid(arrays)

    def _block_quad_weights(self, block: Block) -> np.ndarray:
        if len(block) == 0:
            return np.ones(1, dtype=float)
        one_d_weights = [self.coord_weights_[j] for j in block]
        mesh = np.meshgrid(*one_d_weights, indexing='ij')
        w = np.prod(np.stack(mesh, axis=-1), axis=-1)
        return w.reshape(-1)

    def _build_projection_maps(self) -> Dict[Tuple[Block, Block], np.ndarray]:
        maps: Dict[Tuple[Block, Block], np.ndarray] = {}
        for block in self.closure_:
            for sub in strict_subblocks(block):
                if len(sub) == 0:
                    maps[block, sub] = np.zeros(len(self.block_grids_[block]), dtype=int)
                    continue
                positions = [block.index(j) for j in sub]
                idx_map = []
                for s in self.block_grids_[block]:
                    sub_key = _key(s[positions])
                    idx_map.append(self.grid_index_[sub][sub_key])
                maps[block, sub] = np.asarray(idx_map, dtype=int)
        return maps

    def _kernel_normalizers(self, eval_grid: np.ndarray, block: Block) -> np.ndarray:
        quad_grid = self.quad_block_grids_[block]
        quad_w = self.quad_block_weights_[block]
        kernel = gaussian_product_kernel(quad_grid, eval_grid, self.bandwidth)
        mass = quad_w @ kernel
        return np.maximum(mass, 1e-12)

    def _normalized_kernel(self, obs_grid: np.ndarray, eval_grid: np.ndarray, block: Block) -> np.ndarray:
        kernel = gaussian_product_kernel(obs_grid, eval_grid, self.bandwidth)
        return kernel / self._kernel_normalizers(eval_grid, block)[None, :]

    def _compute_smoothed_mu_bar(self, mu_bar_model, X: np.ndarray, block: Block) -> np.ndarray:
        eval_grid = self.block_grids_[block]
        quad_grid = self.quad_block_grids_[block]
        quad_w = self.quad_block_weights_[block]
        n = X.shape[0]
        M_eval = eval_grid.shape[0]
        M_quad = quad_grid.shape[0]
        if len(block) == 0:
            return np.asarray(mu_bar_model.predict(X), dtype=float)[:, None]
        design = np.hstack([np.tile(quad_grid, (n, 1)), np.repeat(X, repeats=M_quad, axis=0)])
        mu_grid = np.asarray(mu_bar_model.predict(design), dtype=float).reshape(n, M_quad)
        kernel_mat = self._normalized_kernel(quad_grid, eval_grid, block)
        return mu_grid * quad_w[None, :] @ kernel_mat

    def _build_second_stage_sample(self, X: np.ndarray, block: Block) -> Tuple[np.ndarray, np.ndarray]:
        grid = self.block_grids_[block]
        n = X.shape[0]
        M = len(grid)
        Z = []
        target = []
        for i in range(n):
            x_i = X[i]
            for m in range(M):
                s = grid[m]
                Z.append(self.feature_map(block, s, x_i))
                target.append(self.gamma_phi_[block][i, m])
        return (np.asarray(Z, dtype=float), np.asarray(target, dtype=float))

    def _build_second_stage_sample_from_gamma_phi(self, X: np.ndarray, gamma_phi_dict: Dict[Block, np.ndarray], block: Block) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        grid = self.block_grids_[block]
        n = X.shape[0]
        M = len(grid)
        Z = []
        target = []
        unit_ids = []
        for i in range(n):
            x_i = X[i]
            for m in range(M):
                s = grid[m]
                Z.append(self.feature_map(block, s, x_i))
                target.append(gamma_phi_dict[block][i, m])
                unit_ids.append(i)
        return (np.asarray(Z, dtype=float), np.asarray(target, dtype=float), np.asarray(unit_ids, dtype=int))

def _clip_ipw(raw_ipw: np.ndarray, ipw_clip: float) -> np.ndarray:
    return np.clip(np.asarray(raw_ipw, dtype=float), 0.0, float(ipw_clip))

def build_gamma_eta_dict_from_proxy_terms(proxy_terms: dict, ipw_clip: float):
    eta_plugin = proxy_terms['eta_plugin']
    eta_resid_mult = proxy_terms['eta_resid_mult']
    eta_raw_ipw = proxy_terms['eta_raw_ipw']
    gamma_eta = {}
    for block in proxy_terms['closure']:
        plugin = np.asarray(eta_plugin[block], dtype=float)
        resid_mult = np.asarray(eta_resid_mult[block], dtype=float)
        raw_ipw = np.asarray(eta_raw_ipw[block], dtype=float)
        gamma_eta[block] = plugin + resid_mult * _clip_ipw(raw_ipw, ipw_clip)
    return gamma_eta

class StructuredBlockDRNonparametric(StructuredBlockDRNaturalTuning):

    def __init__(self, family='adjacent', bandwidth=0.1, n_folds=3, eval_grid_size=5, quad_grid_size=9, outcome_learner=None, density_learner='locscale_gaussian_linear', second_stage_learner=None, ipw_clip=1.0, random_state=0):
        default = {'name': 'rff_ridge_tuned', 'params': {'gamma': 0.2, 'n_components': 1000}}
        super().__init__(family=family, bandwidth=bandwidth, n_folds=n_folds, eval_grid_size=eval_grid_size, quad_grid_size=quad_grid_size, outcome_learner=outcome_learner or default, density_learner=density_learner, second_stage_learner=second_stage_learner or default, ipw_clip=ipw_clip, random_state=random_state)

def resolve_stabilization_alpha(alpha: Union[None, float, str], n_samples: int) -> float:
    if alpha is None:
        return 0.0
    if alpha == 'n^-1/3':
        return float(n_samples) ** (-1.0 / 3.0)
    value = float(alpha)
    if not 0.0 <= value < 1.0:
        raise ValueError('stabilization_alpha must lie in [0, 1).')
    return value

def _summary(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {'p01': np.nan, 'median': np.nan, 'p99': np.nan, 'max_abs': np.nan}
    return {'p01': float(np.quantile(finite, 0.01)), 'median': float(np.median(finite)), 'p99': float(np.quantile(finite, 0.99)), 'max_abs': float(np.max(np.abs(finite)))}

def winsorize_block_grid(values: np.ndarray, alpha: float) -> Tuple[np.ndarray, Dict[str, object]]:
    values = np.asarray(values, dtype=float)
    stable = values.copy()
    finite = np.isfinite(stable)
    if not np.all(finite):
        replacement = np.nanmedian(np.where(finite, stable, np.nan), axis=0)
        replacement = np.where(np.isfinite(replacement), replacement, 0.0)
        stable = np.where(finite, stable, replacement[None, :])
    if alpha <= 0.0:
        return (stable, {'alpha': float(alpha), 'lower_fraction': 0.0, 'upper_fraction': 0.0, 'nonfinite_fraction': float(np.mean(~finite)), 'before': _summary(values), 'after': _summary(stable)})
    lower = np.quantile(stable, alpha / 2.0, axis=0)
    upper = np.quantile(stable, 1.0 - alpha / 2.0, axis=0)
    low_mask = stable < lower[None, :]
    high_mask = stable > upper[None, :]
    clipped = np.clip(stable, lower[None, :], upper[None, :])
    return (clipped, {'alpha': float(alpha), 'lower_fraction': float(np.mean(low_mask)), 'upper_fraction': float(np.mean(high_mask)), 'nonfinite_fraction': float(np.mean(~finite)), 'before': _summary(values), 'after': _summary(clipped)})

class StructuredBlockDRStabilizedNonparametric(StructuredBlockDRNonparametric):

    def __init__(self, *args, stabilization_stage: str='none', stabilization_alpha: Union[None, float, str]=None, stabilization_scope: str='block_grid', **kwargs):
        super().__init__(*args, **kwargs)
        if stabilization_stage not in {'none', 'gamma_eta', 'gamma_phi'}:
            raise ValueError("stabilization_stage must be one of {'none', 'gamma_eta', 'gamma_phi'}.")
        if stabilization_scope != 'block_grid':
            raise ValueError('Only block_grid stabilization_scope is supported.')
        self.stabilization_stage = stabilization_stage
        self.stabilization_alpha = stabilization_alpha
        self.stabilization_scope = stabilization_scope
        self.stabilization_diagnostics_ = []
        self.stabilization_n_samples_ = None

    def _stabilize_dict(self, signals, stage, n_samples):
        alpha = resolve_stabilization_alpha(self.stabilization_alpha, n_samples)
        out = {}
        for (block, values) in signals.items():
            if len(block) == 0 or self.stabilization_stage != stage:
                out[block] = np.asarray(values, dtype=float).copy()
                continue
            (out[block], diag) = winsorize_block_grid(values, alpha)
            self.stabilization_diagnostics_.append({'stage': stage, 'block': list(block), 'block_dim': len(block), **diag})
        return out

    def reconstruct_stabilized_gamma_phi(self, proxy_terms, ipw_clip):
        self.stabilization_diagnostics_ = []
        gamma_eta = build_gamma_eta_dict_from_proxy_terms(proxy_terms, ipw_clip)
        n_samples = next(iter(gamma_eta.values())).shape[0]
        self.stabilization_n_samples_ = int(n_samples)
        gamma_eta = self._stabilize_dict(gamma_eta, 'gamma_eta', n_samples)
        gamma_phi = {}
        for block in proxy_terms['closure']:
            phi = gamma_eta[block].copy()
            if len(block) > 0:
                for sub in strict_subblocks(block):
                    idx_map = proxy_terms['projection_maps'][block, sub]
                    phi -= gamma_phi[sub][:, idx_map]
            gamma_phi[block] = phi
        gamma_phi = self._stabilize_dict(gamma_phi, 'gamma_phi', n_samples)
        return gamma_phi

class V5ConditionedStructuredBlockDR(StructuredBlockDRStabilizedNonparametric):

    def __init__(self, *args, density_regressor_spec, **kwargs):
        super().__init__(*args, density_learner='v5_conditioned_locscale_hgb', **kwargs)
        self.density_regressor_spec = density_regressor_spec

    def _fit_block_nuisance(self, X_train: np.ndarray, T_train: np.ndarray, y_train: np.ndarray, block: Block, seed: int) -> Dict[str, object]:
        if len(block) == 0:
            model = make_regressor(self.outcome_learner_spec, random_state=seed, t_dim=0)
            model.fit(X_train, y_train)
            return {'mu_bar_model': model, 'density_model': None}
        T_block = T_train[:, list(block)]
        if T_block.ndim == 1:
            T_block = T_block[:, None]
        mu_bar_model = make_regressor(self.outcome_learner_spec, random_state=seed, t_dim=T_block.shape[1])
        mu_bar_model.fit(np.hstack([T_block, X_train]), y_train)
        density_model = GaussianLocationScaleBlockDensity(mean_regressor_spec=self.density_regressor_spec, scale_regressor_spec=self.density_regressor_spec, random_state=seed + 1, min_sigma=0.001, logvar_eps=1e-06, corr_ridge=0.0001)
        density_model.fit(X_train, T_block)
        return {'mu_bar_model': mu_bar_model, 'density_model': density_model}

class DomainAnchoredANOVA(StructuredBlockDRStabilizedNonparametric):
    grid_mode = 'domain'

    def _initialize_family_and_grids(self, T):
        if self.grid_mode not in GRID_MODES:
            raise ValueError('unknown grid_mode')
        super()._initialize_family_and_grids(T)
        if self.grid_mode == 'observed_quantile':
            return
        if self.eval_grid_size < 2 or self.quad_grid_size < 2:
            raise ValueError('domain grids require at least two nodes per coordinate')
        self.coord_nodes_ = {j: np.linspace(0.0, 1.0, self.eval_grid_size) for j in range(self.n_treatments_)}
        self.coord_weights_ = {j: trapezoid_weights_1d(nodes) for (j, nodes) in self.coord_nodes_.items()}
        self.block_grids_ = {block: self._block_grid_from_nodes(block, self.coord_nodes_) for block in self.closure_}
        self.quad_coord_nodes_ = {j: np.linspace(0.0, 1.0, self.quad_grid_size) for j in range(self.n_treatments_)}
        self.quad_coord_weights_ = {j: trapezoid_weights_1d(nodes) for (j, nodes) in self.quad_coord_nodes_.items()}
        self.quad_block_grids_ = {block: self._block_grid_from_nodes(block, self.quad_coord_nodes_) for block in self.closure_}
        self.quad_block_weights_ = {block: self._block_quad_weights_from_nodes(block, self.quad_coord_weights_) for block in self.closure_}
        self.grid_index_ = {block: {_key(s): index for (index, s) in enumerate(grid)} for (block, grid) in self.block_grids_.items()}
        self.projection_maps_ = self._build_projection_maps()
