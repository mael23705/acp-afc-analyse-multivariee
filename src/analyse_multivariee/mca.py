"""Analyse des correspondances multiples (ACM) = AFC du tableau disjonctif complet.

Extension proposée dans la conclusion du rapport : étendre l'AFC (2 variables) à plus de
deux variables qualitatives simultanément.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .afc import CAResult, correspondence_analysis


@dataclass
class MCAResult:
    ca: CAResult
    raw_inertia_pct: np.ndarray         # taux d'inertie bruts (pessimistes)
    benzecri_pct: np.ndarray            # taux corrigés de Benzécri
    modality_coords: pd.DataFrame
    modality_contrib: pd.DataFrame
    modality_cos2: pd.DataFrame
    variable_of: dict[str, str]         # modalité -> variable
    eta2: pd.DataFrame                  # rapport de corrélation variable-axe (part de l'axe expliquée)


def indicator_matrix(df: pd.DataFrame, variables: list[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Tableau disjonctif complet : une colonne 0/1 par modalité, nommée « variable=modalité »."""
    cols, owner = [], {}
    for v in variables:
        dummies = pd.get_dummies(df[v]).astype(float)
        dummies.columns = [f"{v}={m}" for m in dummies.columns]
        for c in dummies.columns:
            owner[c] = v
        cols.append(dummies)
    return pd.concat(cols, axis=1), owner


def mca(df: pd.DataFrame, variables: list[str], n_axes: int = 4,
        orient: dict[int, tuple[str, int]] | None = None) -> MCAResult:
    Z, owner = indicator_matrix(df, variables)
    Q, m = len(variables), Z.shape[1]
    n_nonzero = m - Q                              # nombre d'axes d'inertie non nulle
    ca = correspondence_analysis(Z, n_axes=n_nonzero, orient=orient)

    lam = ca.eigenvalues
    raw = 100 * lam / lam.sum()
    # Correction de Benzécri : on ne garde que les axes avec lambda > 1/Q
    keep = lam > 1 / Q
    corrected = np.where(keep, (Q / (Q - 1)) ** 2 * (lam - 1 / Q) ** 2, 0.0)
    benz = 100 * corrected / corrected.sum()

    # eta² : part de la variance de l'axe (coordonnées des individus) expliquée par chaque variable
    eta2 = {}
    for v in variables:
        grp = df[v].to_numpy()
        row = []
        for k in range(min(n_axes, ca.row_coords.shape[1])):
            f = ca.row_coords.iloc[:, k].to_numpy()
            between = sum(len(f[grp == g]) * (f[grp == g].mean() - f.mean()) ** 2 for g in np.unique(grp))
            row.append(between / ((f - f.mean()) ** 2).sum())
        eta2[v] = row
    eta2 = pd.DataFrame(eta2, index=[f"Axe {k + 1}" for k in range(len(row))]).T

    return MCAResult(ca=ca, raw_inertia_pct=raw, benzecri_pct=benz,
                     modality_coords=ca.col_coords, modality_contrib=ca.col_contrib,
                     modality_cos2=ca.col_cos2, variable_of=owner, eta2=eta2)
