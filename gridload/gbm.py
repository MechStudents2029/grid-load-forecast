"""Gradient-boosted trees for hourly load (scikit-learn HistGradientBoostingRegressor).

The model is fit on log(load) with squared error, so the boosted trees
approximate a multiplicative (relative-error) fit, which is closer to what
MAPE scores than fitting raw megawatts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DEFAULT_PARAMS = dict(
    learning_rate=0.05,
    max_iter=600,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=0,
)


class GBMLoadModel:
    def __init__(self, **params):
        self.params = {**DEFAULT_PARAMS, **params}
        self.model_: HistGradientBoostingRegressor | None = None
        self.columns_: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GBMLoadModel":
        m = np.isfinite(y.to_numpy(dtype=float))
        self.columns_ = list(X.columns)
        cat = [c in ("dow", "month") for c in self.columns_]
        self.model_ = HistGradientBoostingRegressor(categorical_features=cat, **self.params)
        self.model_.fit(X.loc[m], np.log(y.to_numpy(dtype=float)[m]))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(np.exp(self.model_.predict(X[self.columns_])), index=X.index)
