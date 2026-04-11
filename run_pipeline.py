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

    # -------------------------------------------------------------------------
    # 1. Chargement
    # -------------------------------------------------------------------------
    blocks = load_joda_blocks(
        joint_mat_path=config["paths"]["joint_mat"],
        concentrations_txt_path=config["paths"]["concentrations_txt"],
    )

    print("Shapes bruts :")
    for name, X in blocks.items():
        print(f"  {name} {X.shape}")

    print("\nPremières lignes de conc :")
    print(blocks["conc"][:5])

    block_names = list(blocks.keys())
    raw_blocks  = [blocks[name] for name in block_names]

    # -------------------------------------------------------------------------
    # 2. Prétraitement global (modèle final + visualisations)
    # -------------------------------------------------------------------------
    variance_ratio = config.get("variance_ratio", None)
    max_comp       = config.get("max_components_per_block", 10)

    X_blocks_proc, preprocessors = preprocess_blocks(
        raw_blocks,
        block_names=block_names,
        scale=config.get("scale", True),
        max_components_per_block=max_comp,
        variance_ratio=variance_ratio,
    )

    print("\nShapes après prétraitement :")
    for name, X, proc in zip(block_names, X_blocks_proc, preprocessors):
        evr = proc.explained_variance_ratio_cumsum
        if evr is not None:
            print(f"  {name} {X.shape}  — variance expliquée cumulée (dernière comp.) : {evr[-1]:.3f}")
        else:
            print(f"  {name} {X.shape}")

    # -------------------------------------------------------------------------
    # 3. Noms de features dans l'espace original filtré (avant PCA)
    #    Ces noms correspondent aux colonnes de proc.pca.components_
    # -------------------------------------------------------------------------
    feature_names_original = []
    for j, (name, proc) in enumerate(zip(block_names, preprocessors)):
        n_orig = raw_blocks[j].shape[1]
        all_names = [f"{name}_{i}" for i in range(n_orig)]
        if proc.keep_columns_ is not None:
            kept = np.array(all_names)[proc.keep_columns_]
        else:
            kept = np.array(all_names)
        feature_names_original.append(list(kept))

    # -------------------------------------------------------------------------
    # 4. Modèle RGCCA final
    # -------------------------------------------------------------------------
    tau          = [config["block_tau"][name] for name in block_names]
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

    # -------------------------------------------------------------------------
    # 5. Visualisations
    # -------------------------------------------------------------------------

    # 5a. Projections — un subplot par bloc, scores sign-alignés
    plot_sample_scores(
        scores=model.scores_,
        block_names=block_names,
        output_path=output_dir / "sample_scores.png",
    )

    # 5b. Heatmap corrélations — calculée sur scores sign-alignés
    plot_block_correlations(
        scores=model.scores_,
        block_names=block_names,
        output_path=output_dir / "block_correlations.png",
    )

    # 5c. Poids ramenés dans l'espace original via loadings PCA
    # scores passés pour aligner le signe des poids avec celui des scores
    plot_weight_bars(
        weights=model.weights_,
        block_names=block_names,
        output_dir=output_dir,
        scores=model.scores_,
        preprocessors=preprocessors,
        feature_names=feature_names_original,
        top_k=20,
    )

    # -------------------------------------------------------------------------
    # 6. Évaluation CV — sans fuite de données
    # -------------------------------------------------------------------------
    target_block = block_names.index("conc")

    metrics = repeated_kfold_regression_evaluation(
        raw_blocks=raw_blocks,
        block_names=block_names,
        target_block_index=target_block,
        tau=tau,
        connectivity=connectivity,
        scheme=config["scheme"],
        n_components=config["n_components"],
        max_components_per_block=max_comp,
        scale=config.get("scale", True),
        n_splits=config["cv"]["n_splits"],
        n_repeats=config["cv"]["n_repeats"],
        random_state=config["random_state"],
    )
    save_json(metrics, output_dir / "cv_metrics.json")

    # -------------------------------------------------------------------------
    # 7. Tuning de tau
    # -------------------------------------------------------------------------
    tau_grid = config.get("tau_grid", [0.05, 0.1, 0.25, 0.5, 0.75, 1.0])

    tuning = tune_tau_grid(
        raw_blocks=raw_blocks,
        block_names=block_names,
        target_block_index=target_block,
        tau_grid=tau_grid,
        connectivity=connectivity,
        scheme=config["scheme"],
        n_components=config["n_components"],
        max_components_per_block=max_comp,
        scale=config.get("scale", True),
        n_splits=config["cv"]["n_splits"],
        n_repeats=max(3, config["cv"]["n_repeats"] // 2),
        random_state=config["random_state"],
    )
    save_json(tuning, output_dir / "tau_tuning.json")
    plot_cv_results(tuning, output_dir / "tau_tuning.png")

    # -------------------------------------------------------------------------
    # 8. Résumé
    # -------------------------------------------------------------------------
    summary = {
        "block_names":              block_names,
        "objective_history":        model.objective_history_,
        "final_block_correlations": model.block_correlation_matrix_.tolist(),
        "cv_metrics":               metrics,
        "tau_tuning":               tuning,
    }
    save_json(summary, output_dir / "summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()