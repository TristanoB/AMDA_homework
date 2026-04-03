from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np


def plot_sample_scores(scores: List[np.ndarray], block_names: List[str], output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    for s, name in zip(scores, block_names):
        if s.shape[1] < 2:
            continue
        plt.scatter(s[:, 0], s[:, 1], label=name, alpha=0.7)
    plt.axhline(0, linewidth=1)
    plt.axvline(0, linewidth=1)
    plt.xlabel("Comp 1")
    plt.ylabel("Comp 2")
    plt.title("Projection des échantillons")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_block_correlations(block_corrs: np.ndarray, block_names: List[str], output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.imshow(block_corrs, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(block_names)), block_names, rotation=45, ha="right")
    plt.yticks(range(len(block_names)), block_names)
    plt.title("Corrélation entre blocs (scores comp. 1)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_weight_bars(
    weights: List[np.ndarray],
    feature_names: List[List[str]],
    block_names: List[str],
    output_dir: Path,
    top_k: int = 20,
) -> None:
    for W, names, block in zip(weights, feature_names, block_names):
        w = W[:, 0]
        idx = np.argsort(np.abs(w))[-top_k:]
        idx = idx[np.argsort(w[idx])]

        plt.figure(figsize=(8, max(4, top_k * 0.25)))
        plt.barh(range(len(idx)), w[idx])
        plt.yticks(range(len(idx)), [names[i] for i in idx])
        plt.xlabel("Poids")
        plt.title(f"Top {top_k} poids — {block} — composante 1")
        plt.tight_layout()
        plt.savefig(output_dir / f"weights_{block}.png", dpi=200)
        plt.close()


def plot_cv_results(tuning: dict, output_path: Path) -> None:
    results = tuning["results"]
    tau_vals = [r["tau"] for r in results]
    rmse = [r["rgcca_rmse_mean"] for r in results]
    rmse_std = [r["rgcca_rmse_std"] for r in results]

    plt.figure(figsize=(7, 5))
    plt.errorbar(tau_vals, rmse, yerr=rmse_std, marker="o")
    plt.xlabel("tau")
    plt.ylabel("RMSE CV")
    plt.title("Choix de tau par validation croisée")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()