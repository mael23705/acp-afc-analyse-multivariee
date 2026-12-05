"""Analyse factorielle des correspondances (AFC) et tests d'indépendance.

Notations : N tableau de contingence (I x J), n l'effectif total, P = N / n,
r et c les marges (profils moyens). L'AFC est la SVD de la matrice des résidus standardisés
S = D_r^{-1/2} (P - r c') D_c^{-1/2} ; l'inertie totale vaut chi2 / n.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def contingency(df: pd.DataFrame, row: str, col: str,
                row_order: list[str] | None = None, col_order: list[str] | None = None) -> pd.DataFrame:
    table = pd.crosstab(df[row], df[col])
    if row_order is not None:
        table = table.reindex(row_order)
    if col_order is not None:
        table = table[col_order]
    return table


def expected_counts(table: pd.DataFrame) -> pd.DataFrame:
    N = table.to_numpy(dtype=float)
    return pd.DataFrame(np.outer(N.sum(1), N.sum(0)) / N.sum(), index=table.index, columns=table.columns)


def chi2_statistic(N: np.ndarray) -> float:
    E = np.outer(N.sum(1), N.sum(0)) / N.sum()
    return float(((N - E) ** 2 / E).sum())


def independence_test(table: pd.DataFrame) -> dict:
    """Test du khi² d'indépendance, V de Cramér et effectif théorique minimal."""
    N = table.to_numpy(dtype=float)
    n = N.sum()
    I, J = N.shape
    chi2 = chi2_statistic(N)
    dof = (I - 1) * (J - 1)
    return {
        "chi2": chi2,
        "dof": dof,
        "p_value": float(stats.chi2.sf(chi2, dof)),
        "cramer_v": float(np.sqrt(chi2 / (n * min(I - 1, J - 1)))),
        "min_expected": float(expected_counts(table).to_numpy().min()),
        "n": int(n),
    }


def standardized_residuals(table: pd.DataFrame) -> pd.DataFrame:
    """Résidus standardisés ajustés (O - E) / sqrt(E (1 - r_i)(1 - c_j)) : ~ N(0, 1) sous
    l'indépendance. |z| > 1,96 signale une case sur- ou sous-représentée (seuil 5 %)."""
    N = table.to_numpy(dtype=float)
    n = N.sum()
    r = N.sum(1, keepdims=True) / n
    c = N.sum(0, keepdims=True) / n
    E = n * r @ c
    return pd.DataFrame((N - E) / np.sqrt(E * (1 - r) * (1 - c)), index=table.index, columns=table.columns)


def row_profiles(table: pd.DataFrame) -> pd.DataFrame:
    """Profils lignes en % (distribution des modalités colonnes pour chaque modalité ligne),
    avec le profil moyen en dernière ligne."""
    prof = 100 * table.div(table.sum(axis=1), axis=0)
    prof.loc["Profil moyen"] = 100 * table.sum(axis=0) / table.to_numpy().sum()
    return prof


@dataclass
class CAResult:
    eigenvalues: np.ndarray      # valeurs propres (inertie par axe)
    inertia_pct: np.ndarray      # % d'inertie
    total_inertia: float         # = chi2 / n
    row_coords: pd.DataFrame     # coordonnées principales des lignes
    col_coords: pd.DataFrame
    row_cos2: pd.DataFrame
    col_cos2: pd.DataFrame
    row_contrib: pd.DataFrame    # contributions (%)
    col_contrib: pd.DataFrame


def correspondence_analysis(table: pd.DataFrame, n_axes: int | None = None,
                            orient: dict[int, tuple[str, int]] | None = None) -> CAResult:
    """AFC par SVD des résidus standardisés.

    `orient` = {axe: (modalité, signe)} fixe le signe des axes (arbitraire en théorie)."""
    N = table.to_numpy(dtype=float)
    n = N.sum()
    P = N / n
    r, c = P.sum(1), P.sum(0)
    S = (P - np.outer(r, c)) / np.sqrt(np.outer(r, c))
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    K = n_axes or min(N.shape) - 1
    s, U, V = s[:K], U[:, :K], Vt.T[:, :K]

    F = (U * s) / np.sqrt(r)[:, None]     # coordonnées principales des lignes
    G = (V * s) / np.sqrt(c)[:, None]     # coordonnées principales des colonnes

    if orient:
        for axis, (label, sign) in orient.items():
            if label in table.index:
                ref = F[list(table.index).index(label), axis]
            else:
                ref = G[list(table.columns).index(label), axis]
            if np.sign(ref) != sign:
                F[:, axis] *= -1
                G[:, axis] *= -1

    lam = s ** 2
    d2_row = ((P / r[:, None] - c) ** 2 / c).sum(axis=1)       # distance² du khi² au profil moyen
    d2_col = ((P / c[None, :] - r[:, None]) ** 2 / r[:, None]).sum(axis=0)
    names = [f"Axe {k + 1}" for k in range(K)]
    mk = lambda a, idx: pd.DataFrame(a, index=idx, columns=names)  # noqa: E731
    return CAResult(
        eigenvalues=lam,
        inertia_pct=100 * lam / (S ** 2).sum(),
        total_inertia=float((S ** 2).sum()),
        row_coords=mk(F, table.index),
        col_coords=mk(G, table.columns),
        row_cos2=mk(F ** 2 / d2_row[:, None], table.index),
        col_cos2=mk(G ** 2 / d2_col[:, None], table.columns),
        row_contrib=mk(100 * r[:, None] * F ** 2 / lam, table.index),
        col_contrib=mk(100 * c[:, None] * G ** 2 / lam, table.columns),
    )


def permutation_pvalue(codes_a: np.ndarray, codes_b: np.ndarray, n_a: int, n_b: int,
                       n_perm: int = 10_000, seed: int = 0) -> tuple[float, np.ndarray]:
    """Test de permutation du khi² : on permute au hasard les modalités de la 2e variable
    (ce qui détruit toute liaison) et on compare le khi² observé à la distribution obtenue.
    p = (1 + #{chi2_perm >= chi2_obs}) / (1 + n_perm). Pas d'hypothèse asymptotique."""
    rng = np.random.default_rng(seed)

    def chi2_of(b: np.ndarray) -> float:
        N = np.bincount(codes_a * n_b + b, minlength=n_a * n_b).reshape(n_a, n_b).astype(float)
        return chi2_statistic(N)

    obs = chi2_of(codes_b)
    sims = np.array([chi2_of(rng.permutation(codes_b)) for _ in range(n_perm)])
    return float((1 + (sims >= obs).sum()) / (1 + n_perm)), sims


def bootstrap_cramer_v(codes_a: np.ndarray, codes_b: np.ndarray, n_a: int, n_b: int,
                       n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Distribution bootstrap du V de Cramér (rééchantillonnage des élèves)."""
    rng = np.random.default_rng(seed)
    n = len(codes_a)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        N = np.bincount(codes_a[idx] * n_b + codes_b[idx], minlength=n_a * n_b).reshape(n_a, n_b).astype(float)
        # une ligne ou colonne vide rendrait le khi² indéfini : on ignore les marges nulles
        N = N[N.sum(1) > 0][:, N.sum(0) > 0]
        out[b] = np.sqrt(chi2_statistic(N) / (N.sum() * min(N.shape[0] - 1, N.shape[1] - 1)))
    return out
