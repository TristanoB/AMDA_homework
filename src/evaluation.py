from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RepeatedKFold

from .rgcca import RGCCA


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _robust_multivariate_r2(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    """
    Calcule un R² moyen uniquement sur les sorties dont la variance test
    est suffisamment grande pour que le score soit interprétable.
    """
    r2_values = []

    for j in range(y_true.shape[1]):
        yt = y_true[:, j]
        yp = y_pred[:, j]

        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))

        if ss_tot <= eps:
            continue

        r2_values.append(1.0 - ss_res / ss_tot)

    if not r2_values:
        return float("nan")

    return float(np.mean(r2_values))


def repeated_kfold_regression_evaluation(
    blocks: List[np.ndarray],
    target_block_index: int,
    tau: List[float],
    connectivity: np.ndarray,
    scheme: str,
    n_components: int,
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 42,
) -> Dict[str, float]:
    rkf = RepeatedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    rmse_list = []
    r2_list = []
    baseline_rmse_list = []
    baseline_r2_list = []

    n = blocks[0].shape[0]
    indices = np.arange(n)

    for train_idx, test_idx in rkf.split(indices):
        train_blocks = [X[train_idx] for X in blocks]
        test_blocks = [X[test_idx] for X in blocks]

        model = RGCCA(
            n_components=n_components,
            tau=tau,
            connectivity=connectivity,
            scheme=scheme,
            random_state=random_state,
        )
        model.fit(train_blocks)

        train_scores = model.transform(train_blocks)
        test_scores = model.transform(test_blocks)

        X_train_latent = np.hstack(
            [s for j, s in enumerate(train_scores) if j != target_block_index]
        )
        X_test_latent = np.hstack(
            [s for j, s in enumerate(test_scores) if j != target_block_index]
        )

        y_train = train_blocks[target_block_index]
        y_test = test_blocks[target_block_index]

        n_pls = min(
            n_components,
            X_train_latent.shape[1],
            y_train.shape[1],
            max(1, X_train_latent.shape[0] - 1),
        )

        reg = PLSRegression(n_components=n_pls)
        reg.fit(X_train_latent, y_train)
        y_pred = reg.predict(X_test_latent)

        rmse_list.append(_rmse(y_test, y_pred))
        r2_list.append(_robust_multivariate_r2(y_test, y_pred))

        X_train_base = np.hstack(
            [X for j, X in enumerate(train_blocks) if j != target_block_index]
        )
        X_test_base = np.hstack(
            [X for j, X in enumerate(test_blocks) if j != target_block_index]
        )

        n_pls_base = min(
            5,
            n_components,
            X_train_base.shape[1],
            y_train.shape[1],
            max(1, X_train_base.shape[0] - 1),
        )

        base_reg = PLSRegression(n_components=n_pls_base)
        base_reg.fit(X_train_base, y_train)
        y_pred_base = base_reg.predict(X_test_base)

        baseline_rmse_list.append(_rmse(y_test, y_pred_base))
        baseline_r2_list.append(_robust_multivariate_r2(y_test, y_pred_base))

    return {
        "rgcca_rmse_mean": float(np.nanmean(rmse_list)),
        "rgcca_rmse_std": float(np.nanstd(rmse_list)),
        "rgcca_r2_mean": float(np.nanmean(r2_list)),
        "rgcca_r2_std": float(np.nanstd(r2_list)),
        "baseline_rmse_mean": float(np.nanmean(baseline_rmse_list)),
        "baseline_rmse_std": float(np.nanstd(baseline_rmse_list)),
        "baseline_r2_mean": float(np.nanmean(baseline_r2_list)),
        "baseline_r2_std": float(np.nanstd(baseline_r2_list)),
    }


def tune_tau_grid(
    blocks: List[np.ndarray],
    target_block_index: int,
    tau_grid: List[float],
    connectivity: np.ndarray,
    scheme: str,
    n_components: int,
    n_splits: int = 5,
    n_repeats: int = 5,
    random_state: int = 42,
) -> Dict[str, object]:
    results = []

    for tau_value in tau_grid:
        tau = [tau_value] * len(blocks)

        metrics = repeated_kfold_regression_evaluation(
            blocks=blocks,
            target_block_index=target_block_index,
            tau=tau,
            connectivity=connectivity,
            scheme=scheme,
            n_components=n_components,
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=random_state,
        )

        results.append({
            "tau": tau_value,
            **metrics,
        })

    best = min(results, key=lambda d: d["rgcca_rmse_mean"])

    return {
        "results": results,
        "best_tau": best["tau"],
        "selection_metric": "rgcca_rmse_mean",
    }