"""Fit the published estimator using observed X, T and y only."""
from __future__ import annotations
import copy
import numpy as np
from .estimator import (StructuredBlockDRStabilizedNonparametric,
    V5ConditionedStructuredBlockDR, DomainAnchoredANOVA)
from .learners import make_regressor


def fit_model(X, T, y, config, seed=0):
    """Return a fitted model; predict(T, X) or predict_surface(X, T_eval)."""
    config = copy.deepcopy(config)
    X, T, y = np.asarray(X, dtype=float), np.asarray(T, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or T.ndim != 2 or y.ndim != 1 or not len(X) == len(T) == len(y):
        raise ValueError('Expected aligned X, T matrices and y vector')
    if not all(np.isfinite(a).all() for a in (X,T,y)):
        raise ValueError('Observed inputs must be finite')
    kwargs = dict(family=config['family'],
        bandwidth=config['bandwidth_ratio'] * float(np.mean(np.std(T, axis=0))),
        n_folds=config['n_folds'], eval_grid_size=config['eval_grid_size'],
        quad_grid_size=config['quad_grid_size'], outcome_learner=config['outcome_learner'],
        second_stage_learner=config['second_stage_by_block_dim']['1'], ipw_clip=np.inf,
        stabilization_stage=config['stabilization_stage'],
        stabilization_alpha=config['stabilization_alpha'], random_state=int(seed))
    if 'density_regressor' in config:
        model = V5ConditionedStructuredBlockDR(
            density_regressor_spec=config['density_regressor'], **kwargs)
    else:
        cls = DomainAnchoredANOVA if config.get('grid_mode') == 'domain' else StructuredBlockDRStabilizedNonparametric
        model = cls(density_learner=config['density_learner'], **kwargs)
    proxy = model.compute_oof_proxy_terms(X, T, y)
    model.gamma_phi_ = model.reconstruct_stabilized_gamma_phi(proxy, config['ipw_clip'])
    model.block_models_ = {}
    for block in model.family_:
        learner = make_regressor(config['second_stage_by_block_dim'][str(len(block))],
            random_state=seed, t_dim=len(block))
        design, target = model._build_second_stage_sample(X, block)
        learner.fit(design, target)
        model.block_models_[block] = learner
    return model
