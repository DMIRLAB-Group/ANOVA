"""Observed-data 80/20 holdout selection, followed by a full-data fit."""
from __future__ import annotations
import numpy as np
from .fit import fit_model

FAMILIES = ('main', 'adjacent', 'all_pairs')


def select_family(X, T, y, configs, seed):
    """Use factual squared loss; no test surface or support information is accepted."""
    order = np.random.default_rng(np.random.SeedSequence([seed, 62027])).permutation(len(y))
    cut = int(.8 * len(y))
    training, validation = np.sort(order[:cut]), np.sort(order[cut:])
    if len(validation) < 2 or set(configs) != set(FAMILIES):
        raise ValueError('Selection needs three configurations and at least two validation observations')
    losses = {}
    for family in FAMILIES:
        model = fit_model(X[training], T[training], y[training], configs[family], seed)
        prediction = np.asarray(model.predict(T[validation], X[validation])).reshape(-1)
        if prediction.shape != y[validation].shape or not np.isfinite(prediction).all():
            raise ValueError('Invalid factual prediction')
        losses[family] = (y[validation] - prediction) ** 2
    means = {f:float(np.mean(losses[f])) for f in FAMILIES}
    best = min(FAMILIES, key=lambda f:(means[f], FAMILIES.index(f)))
    se = float(np.std(losses[best], ddof=1) / np.sqrt(len(validation)))
    threshold = means[best] + se
    selected = next(f for f in FAMILIES if means[f] <= threshold + 1e-12)
    return dict(selected=selected, best_validation=best, means=means,
        best_standard_error=se, threshold=threshold,
        training_rows=len(training), validation_rows=len(validation))
