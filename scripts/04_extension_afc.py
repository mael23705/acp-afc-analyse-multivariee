"""Extension AFC (non traitée dans le rapport, mais proposée dans ses recommandations) :
1. Robustesse de la liaison Mjob x reason : test de permutation et IC bootstrap du V de Cramér.
2. Autres croisements suggérés (reason x Fjob, reason x Medu) pour tester si l'effet « milieu familial » se confirme.
3. ACM sur plusieurs variables qualitatives à la fois (Mjob, Fjob, reason, higher).
"""
import json

import numpy as np
import pandas as pd

from _common import RESULTS
from analyse_multivariee import afc, data, mca, plots

students = data.load_students()


def codes(series: pd.Series, order=None):
    cat = pd.Categorical(series, categories=order) if order else pd.Categorical(series)
    return cat.codes.astype(int), len(cat.categories)


# ---- 1. Robustesse de la liaison Mjob x reason ----------------------------------------------
a, na = codes(students["Mjob_fr"], data.MJOB_ORDER)
b, nb = codes(students["reason_fr"], data.REASON_ORDER)
table = afc.contingency(students, "Mjob_fr", "reason_fr", data.MJOB_ORDER, data.REASON_ORDER)
test = afc.independence_test(table)
p_perm, sims = afc.permutation_pvalue(a, b, na, nb, n_perm=10_000, seed=0)
vboot = afc.bootstrap_cramer_v(a, b, na, nb, n_boot=2000, seed=0)
v_lo, v_hi = np.percentile(vboot, [2.5, 97.5])
plots.permutation_plot(sims, test["chi2"], p_perm)

# ---- 2. Autres croisements avec « reason » -----------------------------------------------------
rows = []
for var, label in [("Mjob", "Métier de la mère"), ("Fjob", "Métier du père"), ("Medu", "Niveau d'études de la mère (0-4)")]:
    col = students[var] if var != "Fjob" else students["Fjob_fr"]
    col = students["Mjob_fr"] if var == "Mjob" else col
    t = pd.crosstab(col, students["reason_fr"])
    r = afc.independence_test(t)
    ca_, na_ = codes(col)
    cb_, nb_ = codes(students["reason_fr"])
    p_pm, _ = afc.permutation_pvalue(ca_, cb_, na_, nb_, n_perm=5_000, seed=1)
    rows.append({"croisement": f"{label} x reason", "chi2": r["chi2"], "ddl": r["dof"], "p_asymptotique": r["p_value"],
                 "p_permutation": p_pm, "V_Cramér": r["cramer_v"], "effectif_théorique_min": r["min_expected"]})
cross = pd.DataFrame(rows).set_index("croisement")
cross.round(4).to_csv(RESULTS / "ext_afc_autres_croisements.csv", encoding="utf-8")

# Liaison entre métier de la mère et du père (homogamie professionnelle)
t_mf = pd.crosstab(students["Mjob_fr"], students["Fjob_fr"])
r_mf = afc.independence_test(t_mf)

# ---- 3. ACM ----------------------------------------------------------------------------------------
df = students[["Mjob_fr", "Fjob_fr", "reason_fr", "higher"]].rename(
    columns={"Mjob_fr": "Mjob", "Fjob_fr": "Fjob", "reason_fr": "reason"})
df["higher"] = df["higher"].map({"yes": "oui", "no": "non"})
m = mca.mca(df, ["Mjob", "Fjob", "reason", "higher"])
mod = pd.concat([m.modality_coords.iloc[:, :3], m.modality_contrib.iloc[:, :2].add_prefix("contrib_%_"),
                 m.modality_cos2.iloc[:, :2].add_prefix("cos2_")], axis=1)
mod.round(3).to_csv(RESULTS / "ext_afc_acm_modalites.csv", encoding="utf-8")
m.eta2.round(3).to_csv(RESULTS / "ext_afc_acm_eta2.csv", encoding="utf-8")
pd.DataFrame({"inertie_brute_%": m.raw_inertia_pct[:6], "Benzécri_%": m.benzecri_pct[:6]},
             index=[f"Axe {k + 1}" for k in range(6)]).round(2).to_csv(RESULTS / "ext_afc_acm_inertie.csv", encoding="utf-8")
plots.mca_plane(m.modality_coords, m.variable_of, m.benzecri_pct)

summary = {
    "Mjob_x_reason": {"chi2": round(test["chi2"], 3), "p_asymptotique": round(test["p_value"], 4),
                      "p_permutation_10000": round(p_perm, 4), "V": round(test["cramer_v"], 4),
                      "V_IC95_bootstrap": [round(float(v_lo), 3), round(float(v_hi), 3)]},
    "Mjob_x_Fjob": {k: round(v, 4) for k, v in r_mf.items()},
    "ACM": {"inertie_brute_%": m.raw_inertia_pct[:4].round(2).tolist(), "Benzecri_%": m.benzecri_pct[:4].round(2).tolist()},
}
(RESULTS / "ext_afc_resume.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(json.dumps(summary, ensure_ascii=False, indent=2)); print(cross.round(4))
print(mod.round(2)); print(m.eta2.round(3)); print(pd.Series(m.raw_inertia_pct[:6]).round(2).tolist(), m.benzecri_pct[:6].round(1))
print(t_mf)
