from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import re
import pandas as pd
from scipy.io import loadmat


class DataLoadingError(RuntimeError):
    pass


def _flatten_if_tensor(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return np.asarray(arr, dtype=float)
    if arr.ndim < 2:
        raise DataLoadingError(f"Bloc invalide, ndim={arr.ndim}")
    n = arr.shape[0]
    return np.asarray(arr.reshape(n, -1), dtype=float)


def _find_block(mat_dict: dict, candidate_names: list[str], block_label: str) -> np.ndarray:
    for name in candidate_names:
        if name in mat_dict:
            arr = mat_dict[name]
            if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.number):
                return arr

    raise DataLoadingError(
        f"Impossible de trouver le bloc '{block_label}' dans le fichier .mat. "
        f"Variables disponibles : {[k for k in mat_dict.keys() if not k.startswith('__')]}"
    )


def _extract_numeric(mat_obj):
    """
    Extrait les données numériques d'un objet Matlab (array ou struct).
    """
    if isinstance(mat_obj, np.ndarray) and mat_obj.dtype.names is None:
        return mat_obj

    # cas struct Matlab → prendre le champ 'data'
    if isinstance(mat_obj, np.ndarray) and mat_obj.dtype.names is not None:
        if "data" in mat_obj.dtype.names:
            return mat_obj["data"][0, 0]

    raise DataLoadingError("Impossible d'extraire les données numériques du bloc.")


def _load_joint_mat_blocks(path: str | Path) -> Dict[str, np.ndarray]:
    mat = loadmat(path)

    try:
        nmr_raw = _extract_numeric(mat["X"])
        eem_raw = _extract_numeric(mat["Y"])
        lcms_raw = _extract_numeric(mat["Z"])
    except KeyError:
        raise DataLoadingError(
            f"Variables trouvées dans le fichier : {[k for k in mat.keys() if not k.startswith('__')]}"
        )

    nmr = _flatten_if_tensor(nmr_raw)
    eem = _flatten_if_tensor(eem_raw)
    lcms = _flatten_if_tensor(lcms_raw)

    return {
        "nmr": nmr,
        "lcms": lcms,
        "eem": eem,
    }


def _load_concentrations_txt(path: str | Path) -> np.ndarray:
    """
    Lit un fichier texte de concentrations même si :
    - il contient des entêtes,
    - des espaces/tabulations irréguliers,
    - des lignes de tailles différentes,
    - du texte mélangé aux valeurs.
    """
    rows = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # extrait tous les nombres de la ligne
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)

            if nums:
                rows.append([float(x) for x in nums])

    if not rows:
        raise DataLoadingError("Impossible de lire le fichier de concentrations : aucune valeur numérique trouvée.")

    # on garde la taille de ligne la plus fréquente
    lengths = [len(r) for r in rows]
    unique_lengths, counts = np.unique(lengths, return_counts=True)
    target_len = unique_lengths[np.argmax(counts)]

    rows = [r for r in rows if len(r) == target_len]

    conc = np.asarray(rows, dtype=float)

    if conc.shape[1] < 1:
        raise DataLoadingError("Le fichier de concentrations ne contient aucune colonne exploitable.")

    return conc


def load_joda_blocks(
    joint_mat_path: str | Path,
    concentrations_txt_path: str | Path,
) -> Dict[str, np.ndarray]:
    blocks = _load_joint_mat_blocks(joint_mat_path)
    conc = _load_concentrations_txt(concentrations_txt_path)

    # JODA doit contenir 5 concentrations
    if conc.shape[1] == 6:
        # cas le plus probable : une colonne d'identifiant + 5 concentrations
        conc = conc[:, -5:]

    nmr = blocks["nmr"]
    lcms = blocks["lcms"]
    eem = blocks["eem"]

    n = {nmr.shape[0], lcms.shape[0], eem.shape[0], conc.shape[0]}
    if len(n) != 1:
        raise DataLoadingError(
            f"Les blocs n'ont pas le même nombre d'échantillons : "
            f"NMR={nmr.shape[0]}, LCMS={lcms.shape[0]}, EEM={eem.shape[0]}, CONC={conc.shape[0]}"
        )

    return {
        "nmr": nmr,
        "lcms": lcms,
        "eem": eem,
        "conc": conc,
    }