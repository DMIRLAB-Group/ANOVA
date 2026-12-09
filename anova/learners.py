"""Paper HGB, Gaussian location-scale density and tensor-spline learners."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Union
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler, PolynomialFeatures
from sklearn.kernel_approximation import RBFSampler


def make_regressor(spec='pure_linear', random_state=0, t_dim=None):
    """Construct a paper learner or a simple optional linear/polynomial learner."""
    if isinstance(spec, dict):
        name = spec['name'].lower()
        p = spec.get('params', {})
        if name == 'hgb_tuned':
            return HistGradientBoostingRegressor(
                learning_rate=float(p.get('learning_rate', 0.05)),
                max_iter=int(p.get('max_iter', 300)),
                max_leaf_nodes=int(p.get('max_leaf_nodes', 31)),
                min_samples_leaf=int(p.get('min_samples_leaf', 20)),
                l2_regularization=float(p.get('l2_regularization', 1e-2)),
                early_stopping=False, random_state=random_state)
        if name == 'tensor_spline_vc_generic':
            return TensorSplineVCRegressor(t_dim=int(t_dim or 1),
                n_knots=int(p.get('n_knots', 4)), degree=int(p.get('degree', 2)))
        if name == 'rff_ridge_tuned':
            return Pipeline([
                ('scale', StandardScaler()),
                ('feat', RBFSampler(gamma=float(p.get('gamma', .2)),
                    n_components=int(p.get('n_components', 1000)), random_state=random_state)),
                ('reg', RidgeCV(alphas=np.logspace(-4, 4, 17)))])
        if name == 'polynomial':
            return Pipeline([
                ('scale', StandardScaler()),
                ('poly', PolynomialFeatures(degree=int(p.get('degree', 2)), include_bias=False)),
                ('reg', Ridge(alpha=float(p.get('alpha', 1.))))])
        raise ValueError('Unknown learner: ' + name)
    if isinstance(spec, str):
        if spec in ('pure_linear', 'linear_raw'):
            return Pipeline([('scale', StandardScaler()), ('reg', Ridge(alpha=1.))])
        if spec in ('linear', 'polynomial'):
            # Retain the historical meaning of the string 'linear': quadratic Ridge.
            return make_regressor({'name':'polynomial', 'params':{'degree':2}}, random_state, t_dim)
        raise ValueError('Unknown learner: ' + spec)
    if callable(spec):
        return spec()
    return clone(spec)


def make_density_model(name='locscale_gaussian_hgb', random_state=0):
    if name == 'locscale_gaussian_hgb':
        mean = scale = {'name':'hgb_tuned', 'params':{'min_samples_leaf':20, 'l2_regularization':.1}}
    elif name == 'locscale_gaussian_linear':
        mean, scale = 'linear', 'pure_linear'
    elif name == 'locscale_gaussian':
        mean = scale = 'pure_linear'
    else:
        raise ValueError('Unknown density learner: ' + name)
    return GaussianLocationScaleBlockDensity(mean_regressor_spec=mean,
        scale_regressor_spec=scale, random_state=random_state,
        min_sigma=1e-3, logvar_eps=1e-6, corr_ridge=1e-4)

class TensorSplineVCRegressor(BaseEstimator, RegressorMixin):

    def __init__(self, t_dim=1, n_knots=4, degree=2):
        self.t_dim = t_dim
        self.n_knots = n_knots
        self.degree = degree

    def _features(self, X, fit=False):
        X = np.asarray(X, dtype=float)
        treatment = X[:, :self.t_dim]
        covariates = X[:, self.t_dim:]
        if fit:
            self.treatment_splines_ = [SplineTransformer(n_knots=self.n_knots, degree=self.degree, include_bias=True).fit(treatment[:, [j]]) for j in range(self.t_dim)]
            self.x_scaler_ = StandardScaler().fit(covariates)
        bases = [spline.transform(treatment[:, [j]]) for (j, spline) in enumerate(self.treatment_splines_)]
        tensor = bases[0]
        for basis in bases[1:]:
            tensor = (tensor[:, :, None] * basis[:, None, :]).reshape(len(X), -1)
        x_scaled = self.x_scaler_.transform(covariates)
        x_design = np.column_stack([np.ones(len(X)), x_scaled])
        return (tensor[:, :, None] * x_design[:, None, :]).reshape(len(X), -1)

    def fit(self, X, y):
        design = self._features(X, fit=True)
        target = np.asarray(y, dtype=float).reshape(-1)
        self.ridge_fallback_ = False
        try:
            self.model_ = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(design, target)
        except np.linalg.LinAlgError:
            self.ridge_fallback_ = True
            self.model_ = Ridge(alpha=1.0, solver='lsqr').fit(design, target)
        return self

    def predict(self, X):
        return self.model_.predict(self._features(X))
@dataclass
class GaussianLocationScaleBlockDensity:
    mean_regressor_spec: Union[str, object, Callable[[], object]] = 'pure_linear'
    scale_regressor_spec: Union[str, object, Callable[[], object]] = 'pure_linear'
    random_state: int = 0
    min_sigma: float = 0.001
    logvar_eps: float = 1e-06
    corr_ridge: float = 0.0001

    def fit(self, X: np.ndarray, T_block: np.ndarray):
        X = np.asarray(X, dtype=float)
        T_block = np.asarray(T_block, dtype=float)
        if T_block.ndim == 1:
            T_block = T_block[:, None]
        (n, d) = T_block.shape
        self.dim_ = d
        self.n_features_in_ = X.shape[1]
        self.mean_models_ = []
        mu_hat = np.zeros((n, d), dtype=float)
        for j in range(d):
            model = make_regressor(self.mean_regressor_spec, random_state=self.random_state + j)
            model.fit(X, T_block[:, j])
            self.mean_models_.append(model)
            mu_hat[:, j] = model.predict(X)
        resid = T_block - mu_hat
        self.scale_models_ = []
        sigma_hat = np.zeros((n, d), dtype=float)
        for j in range(d):
            target = np.log(resid[:, j] ** 2 + self.logvar_eps)
            model = make_regressor(self.scale_regressor_spec, random_state=self.random_state + 1000 + j)
            model.fit(X, target)
            self.scale_models_.append(model)
            logvar_pred = np.asarray(model.predict(X), dtype=float)
            sigma_j = np.sqrt(np.exp(logvar_pred))
            sigma_j = np.clip(sigma_j, self.min_sigma, None)
            sigma_hat[:, j] = sigma_j
        z = resid / sigma_hat
        if d == 1:
            corr = np.array([[1.0]], dtype=float)
        else:
            corr = np.corrcoef(z.T)
            corr = np.asarray(corr, dtype=float)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(corr, 1.0)
        corr += self.corr_ridge * np.eye(d)
        self.corr_ = corr
        self.inv_corr_ = np.linalg.inv(corr)
        (sign, logdet) = np.linalg.slogdet(corr)
        if sign <= 0:
            raise ValueError('Correlation matrix is not positive definite.')
        self.logdet_corr_ = float(logdet)
        return self

    def mean(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        cols = [model.predict(X) for model in self.mean_models_]
        return np.column_stack(cols)

    def sigma(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        cols = []
        for model in self.scale_models_:
            logvar = np.asarray(model.predict(X), dtype=float)
            sig = np.sqrt(np.exp(logvar))
            sig = np.clip(sig, self.min_sigma, None)
            cols.append(sig)
        return np.column_stack(cols)

    def logpdf(self, X: np.ndarray, T_block: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        T_block = np.asarray(T_block, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        if T_block.ndim == 1:
            T_block = T_block[:, None]
        mu = self.mean(X)
        sigma = self.sigma(X)
        z = (T_block - mu) / sigma
        quad = np.einsum('ni,ij,nj->n', z, self.inv_corr_, z)
        d = self.dim_
        log_norm = -0.5 * (d * np.log(2.0 * np.pi) + self.logdet_corr_)
        log_jac = -np.sum(np.log(sigma), axis=1)
        return log_norm + log_jac - 0.5 * quad

    def pdf(self, X: np.ndarray, T_block: np.ndarray) -> np.ndarray:
        return np.exp(self.logpdf(X, T_block))

def gaussian_product_kernel(obs_block: np.ndarray, eval_block: np.ndarray, h: float) -> np.ndarray:
    n = obs_block.shape[0]
    m = eval_block.shape[0]
    d = obs_block.shape[1]
    if d == 0:
        return np.ones((n, m), dtype=float)
    z = (obs_block[:, None, :] - eval_block[None, :, :]) / h
    const = (2.0 * np.pi) ** (-0.5 * d) / h ** d
    return const * np.exp(-0.5 * np.sum(z ** 2, axis=2))
