"""Non-neural baselines on hand-crafted features.

Fast, deterministic, and surprisingly hard to beat on this task. Run these
first: if your model does not clearly beat Ridge, the deep architecture is not
the thing adding value.
"""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_classical(name: str, seed: int = 0):
    name = name.lower()
    if name == "mean":
        return DummyRegressor(strategy="mean")
    if name == "ridge":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-4, 4, 40))),
            ]
        )
    if name == "gbdt":
        return GradientBoostingRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=seed
        )
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
    raise KeyError(f"unknown classical model {name!r}")


def fit_predict(name: str, Xtr, ytr, Xte, seed: int = 0, log_target: bool = True):
    """Fit on train, predict test. Targets are logged by default.

    Cycle lives span roughly 100-3000, so a squared-error fit on the raw label
    is dominated by long-lived cells while MAPE weights every cell equally.
    Fitting in log space lines the objective up with the metric.
    """
    model = build_classical(name, seed)
    ytr_t = np.log(np.clip(ytr, 1e-6, None)) if log_target else ytr
    model.fit(Xtr, ytr_t)
    pred = model.predict(Xte)
    return np.exp(pred) if log_target else pred
