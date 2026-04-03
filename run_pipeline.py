from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from src.data_loading import load_joda_blocks
from src.preprocessing import preprocess_blocks
from src.rgcca import RGCCA
from src.evaluation import repeated_kfold_regression_evaluation, tune_tau_grid
from src.plotting import (
    plot_sample_scores,
    plot_block_correlations,
    plot_weight_bars,
    plot_cv_results,
)
from src.utils import ensure_dir, save_json


def main(config_path: str = "config_example.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = Path(config["paths"]["output_dir"])
    ensure_dir(output_dir)

    blocks = load_joda_blocks(
        joint_mat_path=config["paths"]["joint_mat"],
        concentrations_txt_path=config["paths"]["concentrations_txt"],
    )

    print("Shapes bruts :")
    for name, X in blocks.items():
        print(name, X.shape)

    print("\nPremières lignes de conc :")
    print(blocks["conc"][:5])

    block_names = list(blocks.keys())
    X_blocks = [blocks[name] for name in block_names]

    X_blocks_proc, _ = preprocess_blocks(
        X_blocks,
        block_names=block_names,
        scale=config.get("scale", True),
        max_components_per_block=config.get("max_components_per_block", 10),
    )

    print("\nShapes après prétraitement :")
    for name, X in zip(block_names, X_blocks_proc):
        print(name, X.shape)

    tau = [config["block_tau"][name] for name in block_names]
    connectivity = np.array(config["connectivity"], dtype=float)

    model = RGCCA(
        n_components=config["n_components"],
        tau=tau,
        connectivity=connectivity,
        scheme=config["scheme"],
        max_iter=config["max_iter"],
        tol=config["tol"],
        random_state=config["random_state"],
    )
    model.fit(X_blocks_proc, block_names=block_names)

    plot_sample_scores(
        scores=model.scores_,
        block_names=block_names,
        output_path=output_dir / "sample_scores.png",
    )
    plot_block_correlations(
        block_corrs=model.block_correlation_matrix_,
        block_names=block_names,
        output_path=output_dir / "block_correlations.png",
    )
    plot_weight_bars(
        weights=model.weights_,
        feature_names=model.feature_names_,
        block_names=block_names,
        output_dir=output_dir,
        top_k=20,
    )

    target_block = block_names.index("conc")
    metrics = repeated_kfold_regression_evaluation(
        blocks=X_blocks_proc,
        target_block_index=target_block,
        tau=tau,
        connectivity=connectivity,
        scheme=config["scheme"],
        n_components=config["n_components"],
        n_splits=config["cv"]["n_splits"],
        n_repeats=config["cv"]["n_repeats"],
        random_state=config["random_state"],
    )
    save_json(metrics, output_dir / "cv_metrics.json")

    tau_grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    tuning = tune_tau_grid(
        blocks=X_blocks_proc,
        target_block_index=target_block,
        tau_grid=tau_grid,
        connectivity=connectivity,
        scheme=config["scheme"],
        n_components=config["n_components"],
        n_splits=config["cv"]["n_splits"],
        n_repeats=max(3, config["cv"]["n_repeats"] // 2),
        random_state=config["random_state"],
    )
    save_json(tuning, output_dir / "tau_tuning.json")
    plot_cv_results(tuning, output_dir / "tau_tuning.png")

    summary = {
        "block_names": block_names,
        "objective_history": model.objective_history_,
        "final_block_correlations": model.block_correlation_matrix_.tolist(),
        "cv_metrics": metrics,
        "tau_tuning": tuning,
    }
    save_json(summary, output_dir / "summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()