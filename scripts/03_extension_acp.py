"""Extension ACP (non traitée dans le rapport, mais recommandée dans sa conclusion) :
1. Combien d'axes retenir ? Stabilité des valeurs propres (bootstrap) et analyse parallèle.
2. Classification ascendante hiérarchique (Ward) des pays sur les composantes retenues,
   validation par k-means et croisement avec les régions du monde.
3. Indice synthétique de développement construit sur PC1 et pays atypiques.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _common import RESULTS
from analyse_multivariee import acp, clustering, data, plots

countries = data.load_countries()
X, _ = data.prepare_acp_matrix(countries)
res = acp.pca_normed(X, orient={0: ("Mortalité infantile", +1), 1: ("Densité", +1)})
n, p = X.shape
K = res.n_kaiser

# ---- 1. Stabilité du nombre d'axes -------------------------------------------------------
boot = acp.bootstrap_eigenvalues(X, n_boot=1000, seed=0)
pa = acp.parallel_analysis(n, p, n_sim=1000, seed=0)
stab = pd.DataFrame({
    "lambda_observé": res.eigenvalues[:7],
    "bootstrap_médiane": np.median(boot[:, :7], axis=0),
    "IC95_bas": np.percentile(boot[:, :7], 2.5, axis=0),
    "IC95_haut": np.percentile(boot[:, :7], 97.5, axis=0),
    "P(lambda>1)": (boot[:, :7] > 1).mean(axis=0),
    "seuil_analyse_parallèle": pa[:7],
}, index=[f"PC{k + 1}" for k in range(7)])
stab.round(3).to_csv(RESULTS / "ext_acp_stabilite_valeurs_propres.csv", encoding="utf-8")
plots.bootstrap_eigenvalues_plot(boot, res.eigenvalues)

# Sensibilité au traitement des valeurs manquantes (médiane retenue ; moyenne ; pays complets seulement)
raw = countries[list(data.ACP_VARIABLES)].rename(columns=data.ACP_VARIABLES)
variantes = {"imputation médiane (retenue)": raw.fillna(raw.median()),
             "imputation moyenne": raw.fillna(raw.mean()),
             f"pays complets seulement (n = {len(raw.dropna())})": raw.dropna()}
sens = {}
for nom, Xv in variantes.items():
    r = acp.pca_normed(Xv)
    sens[nom] = {**{f"lambda{k + 1}": r.eigenvalues[k] for k in range(5)},
                 "PC1_%": r.explained[0], "axes_Kaiser": r.n_kaiser}
pd.DataFrame(sens).T.round(2).to_csv(RESULTS / "ext_acp_sensibilite_imputation.csv", encoding="utf-8")
print(pd.DataFrame(sens).T.round(2))

# ---- 2. CAH de Ward sur les K premières composantes ------------------------------------------
S = res.scores.iloc[:, :K].to_numpy()
Z = clustering.ward_linkage(S)
sil = clustering.silhouette_by_k(S, Z, ks=range(2, 9))
sil.round(4).to_csv(RESULTS / "ext_acp_silhouette.csv", encoding="utf-8")
plots.silhouette_plot(sil)

k_best = int(sil.idxmax())
K_CLASSES = 4   # 2e maximum local de la silhouette (k = 2 est optimal mais trop grossier), voir README
chosen = {}
for k in sorted({k_best, K_CLASSES}):
    lab = clustering.ward_labels(Z, k)
    km_lab, ari = clustering.kmeans_agreement(S, lab, k)
    chosen[k] = (lab, ari)

labels, ari = chosen[K_CLASSES]
prof = clustering.cluster_profile(X, labels)
prof.insert(0, "effectif", pd.Series(labels).value_counts().sort_index())
prof.round(1).to_csv(RESULTS / "ext_acp_profil_classes_mediane.csv", encoding="utf-8")
region_by_class = pd.crosstab(labels, countries["Region_fr"].to_numpy())
region_by_class.to_csv(RESULTS / "ext_acp_classes_x_regions.csv", encoding="utf-8")
members = pd.DataFrame({"classe": labels, "region": countries["Region_fr"].to_numpy()}, index=countries.index)
members.to_csv(RESULTS / "ext_acp_classes_pays.csv", encoding="utf-8")

plots.country_projection(
    res.scores, pd.Series([f"Classe {c}" for c in labels], index=countries.index), res.explained,
    label_countries=[], name="ext_acp_03_classes_plan.png",
    title=f"Classes de la CAH (Ward, k = {K_CLASSES}) sur le plan PC1 × PC2")

# ---- 3. Indice synthétique (PC1 orientée « développement ↑ ») et pays atypiques -----------------
index = -res.scores["PC1"]
rank = index.rank(ascending=False).astype(int)
ind = pd.DataFrame({"indice_PC1": index.round(2), "rang": rank, "region": countries["Region_fr"]})
ind.sort_values("rang").to_csv(RESULTS / "ext_acp_indice_pc1.csv", encoding="utf-8")
rho = {c: float(spearmanr(index, X[c])[0]) for c in ["PIB/hab", "Alphabétisation", "Mortalité infantile", "Téléphones"]}

d2_plane = (res.scores.iloc[:, :2] ** 2).sum(axis=1)
atyp = pd.DataFrame({"distance2_plan": d2_plane, "cos2_plan": res.ind_cos2.iloc[:, :2].sum(axis=1),
                     "region": countries["Region_fr"]}).sort_values("distance2_plan", ascending=False).head(10)
atyp.round(2).to_csv(RESULTS / "ext_acp_pays_atypiques.csv", encoding="utf-8")

summary = {
    "axes_kaiser": K,
    "P(lambda5>1)_bootstrap": round(float((boot[:, 4] > 1).mean()), 3),
    "P(lambda4>1)_bootstrap": round(float((boot[:, 3] > 1).mean()), 3),
    "silhouette_par_k": sil.round(3).to_dict(),
    "k_silhouette_max": k_best,
    "k_retenu": K_CLASSES,
    "ARI_kmeans_vs_ward": round(ari, 3),
    "silhouette_k_retenu": round(float(sil[K_CLASSES]), 3),
    "effectifs_classes": pd.Series(labels).value_counts().sort_index().to_dict(),
    "spearman_indice_PC1": {k: round(v, 3) for k, v in rho.items()},
}
(RESULTS / "ext_acp_resume.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=int), encoding="utf-8")

print(stab.round(3)); print(json.dumps(summary, ensure_ascii=False, indent=2, default=int))
print(sil.round(3))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(prof.round(1)); print(region_by_class)
print(ind.sort_values("rang").head(8)); print(ind.sort_values("rang").tail(8)); print(atyp.round(2))
for c in sorted(set(labels)):
    print(c, list(members[members.classe == c].index[:12]))
