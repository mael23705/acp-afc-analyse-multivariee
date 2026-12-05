"""Figures (matplotlib, légendes en français). Chaque fonction enregistre un PNG et le retourne."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = Path(__file__).resolve().parents[2] / "figures"
FIG.mkdir(exist_ok=True)
DPI = 150
BLUE, RED, GREY = "#1f4e79", "#c0392b", "#7f8c8d"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})


def _save(fig, name: str) -> Path:
    path = FIG / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def scree(eigenvalues, parallel=None, name="acp_01_eboulis.png"):
    k = np.arange(1, len(eigenvalues) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(k, eigenvalues, "o-", color=BLUE, label="Valeurs propres")
    ax.axhline(1, color=RED, ls="--", lw=1, label="Seuil de Kaiser (λ = 1)")
    if parallel is not None:
        ax.plot(k, parallel, "s:", color=GREY, label="Analyse parallèle (95e centile du bruit)")
    ax.set_xlabel("Composante principale")
    ax.set_ylabel("Valeur propre λ")
    ax.set_xticks(k)
    ax.set_title("Éboulis des valeurs propres (ACP normée, 15 indicateurs)")
    ax.legend(frameon=False)
    return _save(fig, name)


def correlation_circle(var_corr: pd.DataFrame, explained, name="acp_02_cercle_correlations.png", axes=(0, 1)):
    a, b = axes
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GREY))
    # décalages (en points) pour éviter que les étiquettes de variables voisines se chevauchent
    offsets = {"Superficie": (-22, -8), "Population": (24, 2), "Industrie": (6, -10),
               "Migration nette": (-6, -11), "Terres arables": (0, -10)}
    for var, row in var_corr.iterrows():
        ax.annotate("", xy=(row.iloc[a], row.iloc[b]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1))
        ax.annotate(var, (row.iloc[a], row.iloc[b]), xytext=offsets.get(var, (0, 6)),
                    textcoords="offset points", fontsize=8, ha="center", va="center")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xlabel(f"PC{a + 1} ({explained[a]:.1f} %)")
    ax.set_ylabel(f"PC{b + 1} ({explained[b]:.1f} %)")
    ax.set_title("Cercle des corrélations")
    return _save(fig, name)


def _region_colors(regions: pd.Series) -> dict[str, tuple]:
    groups = sorted(regions.unique())
    cmap = plt.get_cmap("tab10" if len(groups) <= 10 else "tab20")
    return {r: cmap(i) for i, r in enumerate(groups)}


def country_projection(scores: pd.DataFrame, regions: pd.Series, explained, label_countries, name,
                       axes=(0, 1), title="Projection des pays (PC1 × PC2)"):
    a, b = axes
    colors = _region_colors(regions)
    fig, ax = plt.subplots(figsize=(8.2, 6))
    for reg, color in colors.items():
        m = regions == reg
        ax.scatter(scores.loc[m].iloc[:, a], scores.loc[m].iloc[:, b], s=16, color=color, label=reg, alpha=0.9)
    for c in label_countries:
        ax.annotate(c, (scores.loc[c].iloc[a], scores.loc[c].iloc[b]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(f"PC{a + 1} ({explained[a]:.1f} %)")
    ax.set_ylabel(f"PC{b + 1} ({explained[b]:.1f} %)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    return _save(fig, name)


def ca_plane(row_coords, col_coords, inertia, name="afc_02_plan_factoriel.png",
             row_label="Métier de la mère", col_label="Raison du choix de l'école"):
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.scatter(row_coords.iloc[:, 0], row_coords.iloc[:, 1], marker="o", color=BLUE, s=40, label=f"{row_label} (lignes)")
    ax.scatter(col_coords.iloc[:, 0], col_coords.iloc[:, 1], marker="^", color=RED, s=45, label=f"{col_label} (colonnes)")
    for lab, r in row_coords.iterrows():
        ax.annotate(lab, (r.iloc[0], r.iloc[1]), xytext=(4, 4), textcoords="offset points", color=BLUE, fontsize=8)
    for lab, r in col_coords.iterrows():
        ax.annotate(lab, (r.iloc[0], r.iloc[1]), xytext=(4, 4), textcoords="offset points", color=RED, fontsize=8)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(f"Axe 1 ({inertia[0]:.1f} % de l'inertie)")
    ax.set_ylabel(f"Axe 2 ({inertia[1]:.1f} % de l'inertie)")
    ax.set_title("AFC : plan factoriel (représentation simultanée)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    return _save(fig, name)


def residual_heatmap(resid: pd.DataFrame, name="afc_01_residus_standardises.png",
                     title="Résidus standardisés ajustés (|z| > 1,96 : écart significatif à 5 %)"):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    vmax = max(3, np.abs(resid.to_numpy()).max())
    im = ax.imshow(resid.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(resid.shape[1]), resid.columns)
    ax.set_yticks(range(resid.shape[0]), resid.index)
    ax.grid(False)
    for i in range(resid.shape[0]):
        for j in range(resid.shape[1]):
            z = resid.iloc[i, j]
            ax.text(j, i, f"{z:+.2f}" + ("*" if abs(z) > 1.96 else ""), ha="center", va="center", fontsize=9,
                    fontweight="bold" if abs(z) > 1.96 else "normal")
    fig.colorbar(im, ax=ax, shrink=0.8, label="z")
    ax.set_title(title, fontsize=9)
    return _save(fig, name)


def bootstrap_eigenvalues_plot(boot, observed, name="ext_acp_01_stabilite_valeurs_propres.png", n_show=7):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.boxplot(boot[:, :n_show], showfliers=False, positions=np.arange(1, n_show + 1),
               boxprops=dict(color=BLUE), medianprops=dict(color=BLUE), whiskerprops=dict(color=BLUE),
               capprops=dict(color=BLUE))
    ax.plot(np.arange(1, n_show + 1), observed[:n_show], "o", color=RED, label="Valeurs observées")
    ax.axhline(1, color=RED, ls="--", lw=1, label="Seuil de Kaiser")
    ax.set_xlabel("Composante principale")
    ax.set_ylabel("Valeur propre λ")
    ax.set_title("Stabilité des valeurs propres (bootstrap de 1 000 rééchantillonnages de pays)")
    ax.legend(frameon=False)
    return _save(fig, name)


def silhouette_plot(sil: pd.Series, name="ext_acp_02_cah_silhouette.png"):
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.plot(sil.index, sil.values, "o-", color=BLUE)
    best = sil.idxmax()
    ax.plot(best, sil[best], "o", color=RED, ms=9)
    ax.set_xlabel("Nombre de classes k (CAH, critère de Ward)")
    ax.set_ylabel("Silhouette moyenne")
    ax.set_title("Choix du nombre de classes")
    return _save(fig, name)


def permutation_plot(sims, observed, p, name="ext_afc_01_permutation.png"):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.hist(sims, bins=60, color=GREY, alpha=0.8, density=True)
    ax.axvline(observed, color=RED, lw=2, label=f"χ² observé = {observed:.1f}  (p = {p:.4f})")
    ax.set_xlabel("χ² sous l'indépendance (10 000 permutations)")
    ax.set_ylabel("Densité")
    ax.set_title("Test de permutation : Mjob × reason")
    ax.legend(frameon=False)
    return _save(fig, name)


def mca_plane(modalities: pd.DataFrame, owner: dict, benzecri, name="ext_afc_02_acm_plan.png"):
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    variables = list(dict.fromkeys(owner.values()))
    cmap = plt.get_cmap("tab10")
    for i, v in enumerate(variables):
        mods = [m for m in modalities.index if owner[m] == v]
        ax.scatter(modalities.loc[mods].iloc[:, 0], modalities.loc[mods].iloc[:, 1], color=cmap(i), s=36, label=v)
        for m in mods:
            ax.annotate(m.split("=", 1)[1], (modalities.loc[m].iloc[0], modalities.loc[m].iloc[1]),
                        xytext=(3, 3), textcoords="offset points", fontsize=8, color=cmap(i))
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(f"Axe 1 (Benzécri : {benzecri[0]:.1f} %)")
    ax.set_ylabel(f"Axe 2 (Benzécri : {benzecri[1]:.1f} %)")
    ax.set_title("ACM : plan factoriel des modalités")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, name)
