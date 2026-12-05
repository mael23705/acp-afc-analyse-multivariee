"""Partie I : ACP normée sur 227 pays et 15 indicateurs (reproduction du rapport)."""
import json

import numpy as np
import pandas as pd

from _common import RESULTS
from analyse_multivariee import acp, data, plots

countries = data.load_countries()
X, missing = data.prepare_acp_matrix(countries)
data.PROCESSED.mkdir(parents=True, exist_ok=True)
X.assign(Region=countries["Region_fr"]).to_csv(data.PROCESSED / "pays_acp_matrice.csv", encoding="utf-8")
missing.rename("valeurs_manquantes").to_csv(RESULTS / "acp_valeurs_manquantes.csv", encoding="utf-8")

res = acp.pca_normed(X, orient={0: ("Mortalité infantile", +1), 1: ("Densité", +1)})
n, p = X.shape

table = pd.DataFrame({
    "valeur_propre": res.eigenvalues,
    "variance_%": res.explained,
    "cumul_%": res.cumulative,
}, index=[f"PC{k + 1}" for k in range(p)])
table.round(3).to_csv(RESULTS / "acp_valeurs_propres.csv", encoding="utf-8")
res.var_corr.iloc[:, :5].round(3).to_csv(RESULTS / "acp_correlations_variables_axes.csv", encoding="utf-8")
res.var_contrib.iloc[:, :5].round(2).to_csv(RESULTS / "acp_contributions_variables.csv", encoding="utf-8")
res.var_cos2.iloc[:, :5].round(3).to_csv(RESULTS / "acp_cos2_variables.csv", encoding="utf-8")
res.scores.iloc[:, :5].round(3).to_csv(RESULTS / "acp_coordonnees_pays.csv", encoding="utf-8")

# Analyse parallèle de Horn (seuil de bruit) : cohérent avec le critère de Kaiser ?
pa = acp.parallel_analysis(n, p, n_sim=1000, seed=0)

# Pays les mieux représentés / contribuant le plus au plan 1-2
contrib12 = res.ind_contrib.iloc[:, :2].sum(axis=1).sort_values(ascending=False)
labelled = list(contrib12.index[:14])

plots.scree(res.eigenvalues, parallel=pa)
plots.correlation_circle(res.var_corr, res.explained)
plots.country_projection(res.scores, countries["Region_fr"], res.explained, labelled,
                         name="acp_03_projection_pays.png")

summary = {
    "n_pays": n, "n_variables": p,
    "valeurs_propres": res.eigenvalues[:6].round(3).tolist(),
    "variance_expliquee_%": res.explained[:6].round(2).tolist(),
    "cumul_%": res.cumulative[:6].round(2).tolist(),
    "nb_axes_kaiser": res.n_kaiser,
    "seuil_analyse_parallele_95": pa[:6].round(3).tolist(),
    "nb_axes_analyse_parallele": int((res.eigenvalues > pa).sum()),
}
(RESULTS / "acp_resume.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

print(table.head(6).round(3))
print("\nCorrélations variables-axes (PC1..PC3) :")
print(res.var_corr.iloc[:, :3].round(2).sort_values("PC1"))
print("\nContributions % (PC1, PC2) :")
print(res.var_contrib.iloc[:, :2].round(1).sort_values("PC1", ascending=False))
print("\nKaiser :", res.n_kaiser, "| analyse parallèle :", summary["nb_axes_analyse_parallele"])
print("Seuil parallèle :", pa[:6].round(2))
print("\nPays extrêmes PC1 :")
print(res.scores["PC1"].sort_values().head(5).round(2), res.scores["PC1"].sort_values().tail(5).round(2))
