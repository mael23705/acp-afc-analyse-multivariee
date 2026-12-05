import pytest

from analyse_multivariee import data, mca


def test_inertie_totale_acm():
    s = data.load_students()
    df = s[["Mjob_fr", "Fjob_fr", "reason_fr", "higher"]]
    res = mca.mca(df, ["Mjob_fr", "Fjob_fr", "reason_fr", "higher"])
    # Inertie totale d'une ACM = (nb de modalités / nb de variables) - 1 = 16/4 - 1 = 3
    assert res.ca.eigenvalues.sum() == pytest.approx(3.0)
    assert res.benzecri_pct.sum() == pytest.approx(100.0)
