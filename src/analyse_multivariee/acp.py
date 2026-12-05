"""ACP normée implémentée « à la main » (décomposition spectrale de la matrice des corrélations).

Notations : X (n x p) tableau brut, Z tableau centré-réduit, R = Z'Z / n la matrice des corrélations,
R = U diag(lambda) U'. Les composantes sont F = Z U.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PCAResult:
    eigenvalues: np.ndarray        # lambda_1 >= ... >= lambda_p
    explained: np.ndarray          # % de variance par axe
    cumulative: np.ndarray         # % cumulé
    axes: pd.DataFrame             # vecteurs propres U (variables x axes)
    scores: pd.DataFrame           # coordonnées des individus F (n x p)
    var_corr: pd.DataFrame         # corrélation variable-axe = U * sqrt(lambda)
    var_cos2: pd.DataFrame         # qualité de représentation des variables
    var_contrib: pd.DataFrame      # contributions des variables (%)
    ind_cos2: pd.DataFrame         # qualité de représentation des individus
    ind_contrib: pd.DataFrame      # contributions des individus (%)

    @property
    def n_kaiser(self) -> int:
        """Nombre d'axes retenus par la règle de Kaiser (lambda > 1)."""
        return int((self.eigenvalues > 1).sum())


def pca_normed(X: pd.DataFrame, orient: dict[int, tuple[str, int]] | None = None) -> PCAResult:
    """ACP normée de X.

    `orient` fixe le signe (arbitraire en théorie) des axes : {axe: (variable, signe)} impose
    que la corrélation de `variable` avec `axe` ait le signe voulu, pour des figures reproductibles.
    """
    values = X.to_numpy(dtype=float)
    n, p = values.shape
    Z = (values - values.mean(axis=0)) / values.std(axis=0, ddof=0)
    R = Z.T @ Z / n

    lam, U = np.linalg.eigh(R)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]

    if orient:
        for axis, (var, sign) in orient.items():
            j = list(X.columns).index(var)
            if np.sign(U[j, axis]) != sign:
                U[:, axis] *= -1

    F = Z @ U
    axis_names = [f"PC{k + 1}" for k in range(p)]
    var_corr = U * np.sqrt(lam)
    d2 = (F ** 2).sum(axis=1, keepdims=True)  # distance² au centre, dans l'espace complet

    as_df = lambda a, idx: pd.DataFrame(a, index=idx, columns=axis_names)  # noqa: E731
    return PCAResult(
        eigenvalues=lam,
        explained=100 * lam / lam.sum(),
        cumulative=np.cumsum(100 * lam / lam.sum()),
        axes=as_df(U, X.columns),
        scores=as_df(F, X.index),
        var_corr=as_df(var_corr, X.columns),
        var_cos2=as_df(var_corr ** 2, X.columns),
        var_contrib=as_df(100 * U ** 2, X.columns),
        ind_cos2=as_df(F ** 2 / d2, X.index),
        ind_contrib=as_df(100 * F ** 2 / (n * lam), X.index),
    )


def parallel_analysis(n: int, p: int, n_sim: int = 1000, quantile: float = 95, seed: int = 0) -> np.ndarray:
    """Analyse parallèle de Horn : quantile des valeurs propres obtenues sur des données
    gaussiennes indépendantes de même taille (n x p). Un axe est jugé « au-dessus du bruit »
    si sa valeur propre dépasse ce seuil."""
    rng = np.random.default_rng(seed)
    sims = np.empty((n_sim, p))
    for s in range(n_sim):
        sims[s] = np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False))[::-1]
    return np.percentile(sims, quantile, axis=0)


def bootstrap_eigenvalues(X: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Rééchantillonnage bootstrap des pays : valeurs propres de la matrice des corrélations
    (n_boot x p). Mesure la stabilité de la décomposition en axes."""
    rng = np.random.default_rng(seed)
    values = X.to_numpy(dtype=float)
    n, p = values.shape
    out = np.empty((n_boot, p))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        out[b] = np.linalg.eigvalsh(np.corrcoef(values[idx], rowvar=False))[::-1]
    return out
