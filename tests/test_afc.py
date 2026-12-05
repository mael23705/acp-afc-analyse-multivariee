"""L'AFC « maison » doit reproduire exactement les résultats du rapport (section IV)."""
import numpy as np
import pandas as pd
import pytest

from analyse_multivariee import afc, data

RAPPORT = pd.DataFrame(
    [[76, 23, 20, 16], [14, 9, 7, 18], [106, 70, 24, 58], [55, 29, 15, 37], [34, 18, 6, 14]],
    index=data.MJOB_ORDER, columns=data.REASON_ORDER)


@pytest.fixture(scope="module")
def table():
    s = data.load_students()
    return afc.contingency(s, "Mjob_fr", "reason_fr", data.MJOB_ORDER, data.REASON_ORDER)


def test_tableau_de_contingence_identique_au_rapport(table):
    pd.testing.assert_frame_equal(table, RAPPORT, check_names=False, check_dtype=False)
    assert table.to_numpy().sum() == 649


def test_test_du_khi2(table):
    t = afc.independence_test(table)
    assert t["chi2"] == pytest.approx(29.7017, abs=1e-3)
    assert t["dof"] == 12
    assert t["p_value"] == pytest.approx(0.0031, abs=5e-5)
    assert t["cramer_v"] == pytest.approx(0.1235, abs=5e-4)
    assert t["min_expected"] == pytest.approx(5.33, abs=0.01)


def test_inertie_totale_egale_chi2_sur_n(table):
    ca = afc.correspondence_analysis(table)
    t = afc.independence_test(table)
    assert ca.eigenvalues.sum() == pytest.approx(t["chi2"] / t["n"])


def test_valeurs_propres_et_inertie(table):
    ca = afc.correspondence_analysis(table)
    np.testing.assert_allclose(ca.eigenvalues, [0.0343, 0.0109, 0.0006], atol=5e-5)
    np.testing.assert_allclose(ca.inertia_pct, [74.96, 23.78, 1.26], atol=0.01)


def test_coordonnees_du_rapport(table):
    ca = afc.correspondence_analysis(table, orient={0: ("Santé", +1), 1: ("Proximité", +1)})
    assert ca.row_coords.loc["Au foyer", "Axe 1"] == pytest.approx(-0.3196, abs=5e-4)
    assert ca.row_coords.loc["Santé", "Axe 1"] == pytest.approx(0.3476, abs=5e-4)
    assert ca.col_coords.loc["Réputation", "Axe 1"] == pytest.approx(0.2981, abs=5e-4)
    assert ca.col_coords.loc["Proximité", "Axe 2"] == pytest.approx(0.1570, abs=5e-4)


def test_cos2_somment_a_un(table):
    ca = afc.correspondence_analysis(table)
    np.testing.assert_allclose(ca.row_cos2.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(ca.col_cos2.sum(axis=1), 1.0, atol=1e-10)


def test_permutation_proche_du_test_asymptotique(table):
    s = data.load_students()
    a = pd.Categorical(s["Mjob_fr"], data.MJOB_ORDER).codes.astype(int)
    b = pd.Categorical(s["reason_fr"], data.REASON_ORDER).codes.astype(int)
    p, _ = afc.permutation_pvalue(a, b, 5, 4, n_perm=4000, seed=0)
    assert p == pytest.approx(afc.independence_test(table)["p_value"], abs=0.004)
