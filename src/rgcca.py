from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


ArrayList = List[np.ndarray]


@dataclass
class RGCCAResult:
    weights: ArrayList
    scores: ArrayList


class RGCCA:
    def __init__(
        self,
        n_components: int = 2,
        tau: float | List[float] = 1.0,
        connectivity: Optional[np.ndarray] = None,
        scheme: str = "factorial",
        max_iter: int = 500,
        tol: float = 1e-6,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.tau = tau
        self.connectivity = connectivity
        self.scheme = scheme
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.weights_: Optional[ArrayList] = None
        self.scores_: Optional[ArrayList] = None
        self.feature_names_: Optional[List[List[str]]] = None
        self.block_correlation_matrix_: Optional[np.ndarray] = None
        self.objective_history_: List[float] = []
        self.block_names_: Optional[List[str]] = None

    def _scheme_gprime(self, x: float) -> float:
        if self.scheme == "horst":
            return 1.0
        if self.scheme == "centroid":
            return 1.0 if x >= 0 else -1.0
        if self.scheme == "factorial":
            return 2.0 * x
        raise ValueError(f"Schéma inconnu: {self.scheme}")

    def _ensure_tau(self, J: int) -> List[float]:
        if isinstance(self.tau, (int, float)):
            return [float(self.tau)] * J
        tau = [float(x) for x in self.tau]
        if len(tau) != J:
            raise ValueError("tau doit avoir une valeur par bloc")
        return tau

    def _ensure_connectivity(self, J: int) -> np.ndarray:
        if self.connectivity is None:
            return np.ones((J, J), dtype=float) - np.eye(J)
        C = np.asarray(self.connectivity, dtype=float)
        if C.shape != (J, J):
            raise ValueError("connectivity doit être de forme (J, J)")
        return C

    def _Mj(self, X: np.ndarray, tau_j: float) -> np.ndarray:
        n, p = X.shape
        return (1.0 - tau_j) * (X.T @ X) / n + tau_j * np.eye(p)

    def _normalize(self, w: np.ndarray, Mj: np.ndarray) -> np.ndarray:
        denom = np.sqrt(float(w.T @ Mj @ w))
        if denom < 1e-12:
            return w
        return w / denom

    def _objective(self, Y: ArrayList, C: np.ndarray) -> float:
        val = 0.0
        J = len(Y)
        for j in range(J):
            for k in range(J):
                if j == k or C[j, k] == 0:
                    continue
                cov = float(np.cov(Y[j].ravel(), Y[k].ravel(), ddof=0)[0, 1])
                if self.scheme == "horst":
                    val += C[j, k] * cov
                elif self.scheme == "centroid":
                    val += C[j, k] * abs(cov)
                elif self.scheme == "factorial":
                    val += C[j, k] * (cov ** 2)
        return val

    def _fit_one_component(self, blocks: ArrayList, tau: List[float], C: np.ndarray):
        rng = np.random.default_rng(self.random_state)
        J = len(blocks)
        weights = []
        M_list = []

        for X, tau_j in zip(blocks, tau):
            p = X.shape[1]
            w = rng.normal(size=p)
            Mj = self._Mj(X, tau_j)
            w = self._normalize(w, Mj)
            weights.append(w)
            M_list.append(Mj)

        obj_hist: List[float] = []

        for _ in range(self.max_iter):
            old = [w.copy() for w in weights]

            for j in range(J):
                z = np.zeros(blocks[j].shape[0], dtype=float)
                yj = blocks[j] @ weights[j]

                for k in range(J):
                    if j == k or C[j, k] == 0:
                        continue
                    yk = blocks[k] @ weights[k]
                    cov_jk = float(np.cov(yj, yk, ddof=0)[0, 1])
                    z += C[j, k] * self._scheme_gprime(cov_jk) * yk

                grad = blocks[j].T @ z / blocks[j].shape[0]
                if np.linalg.norm(grad) < 1e-12:
                    continue

                weights[j] = np.linalg.solve(M_list[j], grad)
                weights[j] = self._normalize(weights[j], M_list[j])

            Y = [(X @ w).reshape(-1, 1) for X, w in zip(blocks, weights)]
            obj = self._objective(Y, C)
            obj_hist.append(obj)

            delta = max(np.linalg.norm(w - w_old) for w, w_old in zip(weights, old))
            if delta < self.tol:
                break

        scores = [(X @ w).reshape(-1, 1) for X, w in zip(blocks, weights)]
        return weights, scores, obj_hist

    def fit(self, blocks: ArrayList, block_names: Optional[List[str]] = None) -> "RGCCA":
        J = len(blocks)
        tau = self._ensure_tau(J)
        C = self._ensure_connectivity(J)

        self.block_names_ = block_names if block_names is not None else [f"block_{j}" for j in range(J)]
        self.feature_names_ = [
            [f"{self.block_names_[j]}_{i}" for i in range(blocks[j].shape[1])]
            for j in range(J)
        ]

        X_res = [X.copy() for X in blocks]
        all_weights = [np.zeros((X.shape[1], self.n_components)) for X in blocks]
        all_scores = [np.zeros((X.shape[0], self.n_components)) for X in blocks]

        self.objective_history_ = []

        for h in range(self.n_components):
            weights_h, scores_h, obj_hist = self._fit_one_component(X_res, tau, C)
            self.objective_history_.extend(obj_hist)

            for j in range(J):
                w = weights_h[j]
                t = scores_h[j].ravel()
                all_weights[j][:, h] = w
                all_scores[j][:, h] = t

                denom = float(t.T @ t)
                if denom > 1e-12:
                    p = X_res[j].T @ t / denom
                    X_res[j] = X_res[j] - np.outer(t, p)

        self.weights_ = [W.copy() for W in all_weights]
        self.scores_ = [T.copy() for T in all_scores]
        self.block_correlation_matrix_ = self._compute_block_score_correlations(self.scores_)
        return self

    def transform(self, blocks: ArrayList) -> ArrayList:
        if self.weights_ is None:
            raise RuntimeError("Le modèle doit être entraîné avant transform")
        return [X @ W for X, W in zip(blocks, self.weights_)]

    def fit_transform(self, blocks: ArrayList, block_names: Optional[List[str]] = None) -> ArrayList:
        self.fit(blocks, block_names=block_names)
        return self.scores_

    def _compute_block_score_correlations(self, scores: ArrayList) -> np.ndarray:
        J = len(scores)
        corr = np.eye(J)
        first_scores = [s[:, 0] if s.ndim == 2 else s for s in scores]
        for j in range(J):
            for k in range(j + 1, J):
                c = np.corrcoef(first_scores[j], first_scores[k])[0, 1]
                corr[j, k] = c
                corr[k, j] = c
        return corr