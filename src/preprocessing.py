from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class BlockPreprocessor:
    def __init__(
        self,
        scale: bool = True,
        variance_threshold: float = 1e-12,
        max_components: int | None = None,
        apply_pca: bool = True,
    ) -> None:
        self.scale = scale
        self.variance_threshold = variance_threshold
        self.max_components = max_components
        self.apply_pca = apply_pca

        self.keep_columns_: np.ndarray | None = None
        self.imputer = SimpleImputer(strategy="mean")
        self.scaler = StandardScaler(with_mean=True, with_std=scale)
        self.pca: PCA | None = None

    def _select_valid_columns(self, X: np.ndarray) -> np.ndarray:
        not_all_nan = ~np.all(np.isnan(X), axis=0)

        keep = np.zeros(X.shape[1], dtype=bool)
        observed_idx = np.where(not_all_nan)[0]

        if observed_idx.size == 0:
            raise ValueError("Aucune colonne observée dans ce bloc.")

        X_obs = X[:, observed_idx]
        var_obs = np.nanvar(X_obs, axis=0)
        valid_var = np.where(np.isnan(var_obs), 0.0, var_obs) > self.variance_threshold

        keep[observed_idx] = valid_var

        if not np.any(keep):
            raise ValueError("Aucune colonne valide après filtrage.")

        return keep

    def fit(self, X: np.ndarray) -> "BlockPreprocessor":
        self.keep_columns_ = self._select_valid_columns(X)
        Xf = X[:, self.keep_columns_]

        X_imp = self.imputer.fit_transform(Xf)
        X_scaled = self.scaler.fit_transform(X_imp)

        n_samples, n_features = X_scaled.shape

        if self.apply_pca:
            if self.max_components is None:
                n_comp = min(n_samples - 1, n_features)
            else:
                n_comp = min(self.max_components, n_samples - 1, n_features)

            if n_comp < n_features:
                self.pca = PCA(n_components=n_comp, svd_solver="full")
                self.pca.fit(X_scaled)
            else:
                self.pca = None
        else:
            self.pca = None

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.keep_columns_ is None:
            raise RuntimeError("Le préprocesseur doit être fit avant transform.")

        Xf = X[:, self.keep_columns_]
        X_imp = self.imputer.transform(Xf)
        X_scaled = self.scaler.transform(X_imp)

        if self.pca is not None:
            return self.pca.transform(X_scaled)

        return X_scaled

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def preprocess_blocks(
    blocks: List[np.ndarray],
    block_names: List[str],
    scale: bool = True,
    max_components_per_block: int | None = None,
) -> Tuple[List[np.ndarray], List[BlockPreprocessor]]:
    preprocessors: List[BlockPreprocessor] = []
    processed: List[np.ndarray] = []

    for name, X in zip(block_names, blocks):
        apply_pca = name != "conc"

        proc = BlockPreprocessor(
            scale=scale,
            max_components=max_components_per_block,
            apply_pca=apply_pca,
        )
        Xp = proc.fit_transform(X)
        processed.append(Xp)
        preprocessors.append(proc)

    return processed, preprocessors