"""Partie II : AFC du croisement métier de la mère (Mjob) x raison du choix de l'école (reason),
649 élèves (reproduction du rapport)."""
import json

import numpy as np
import pandas as pd

from _common import RESULTS
from analyse_multivariee import afc, data, plots

students = data.load_students()
table = afc.contingency(students, "Mjob_fr", "reason_fr", data.MJOB_ORDER, data.REASON_ORDER)
table.to_csv(data.PROCESSED / "contingence_mjob_reason.csv", encoding="utf-8")

test = afc.independence_test(table)
profiles = afc.row_profiles(table)
resid = afc.standardized_residuals(table)
ca = afc.correspondence_analysis(table, orient={0: ("Santé", +1), 1: ("Proximité", +1)})

# Le rapport exprime les cos² relativement au plan 1-2 (somme des deux axes = 1) ; on fournit
# aussi les cos² dans l'espace complet (l'axe 3 porte 1,3 % de l'inertie).
plane = lambda c2: c2.iloc[:, :2].div(c2.iloc[:, :2].sum(axis=1), axis=0)  # noqa: E731

out = pd.concat([
    pd.concat([ca.row_coords.iloc[:, :2], ca.row_cos2.iloc[:, :2], plane(ca.row_cos2),
               ca.row_contrib.iloc[:, :2]], axis=1, keys=["coord", "cos2_complet", "cos2_plan_1-2", "contrib_%"]),
    pd.concat([ca.col_coords.iloc[:, :2], ca.col_cos2.iloc[:, :2], plane(ca.col_cos2),
               ca.col_contrib.iloc[:, :2]], axis=1, keys=["coord", "cos2_complet", "cos2_plan_1-2", "contrib_%"]),
])
out.round(4).to_csv(RESULTS / "afc_modalites.csv", encoding="utf-8")
profiles.round(1).to_csv(RESULTS / "afc_profils_lignes.csv", encoding="utf-8")
resid.round(2).to_csv(RESULTS / "afc_residus_standardises.csv", encoding="utf-8")
pd.DataFrame({"valeur_propre": ca.eigenvalues, "inertie_%": ca.inertia_pct,
              "cumul_%": np.cumsum(ca.inertia_pct)},
             index=["Axe 1", "Axe 2", "Axe 3"]).round(4).to_csv(RESULTS / "afc_valeurs_propres.csv", encoding="utf-8")

plots.residual_heatmap(resid)
plots.ca_plane(ca.row_coords, ca.col_coords, ca.inertia_pct)

summary = {**{k: (round(v, 4) if isinstance(v, float) else v) for k, v in test.items()},
           "valeurs_propres": ca.eigenvalues.round(4).tolist(),
           "inertie_%": ca.inertia_pct.round(2).tolist(),
           "inertie_totale": round(ca.total_inertia, 5),
           "controle_inertie_egale_chi2_sur_n": bool(np.isclose(ca.total_inertia, test["chi2"] / test["n"]))}
(RESULTS / "afc_resume.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

print(table, "\n", json.dumps(summary, ensure_ascii=False, indent=2))
print("\nRésidus standardisés ajustés :\n", resid.round(2))
print("\nModalités :\n", out.round(3))
