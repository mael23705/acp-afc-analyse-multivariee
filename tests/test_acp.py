"""L'ACP « maison » doit coïncider avec scikit-learn et avec les valeurs du rapport."""
import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from analyse_multivariee import acp, data


@pytest.fixture(scope="module")
def matrix():
    countries = data.load_countries()
    X, missing = data.prepare_acp_matrix(countries)
    return X, missing


def test_dimensions_et_imputation(matrix):
    X, missing = matrix
    assert X.shape == (227, 15)
    assert not X.isna().any().any()
    assert missing.max() == 18          # Alphabétisation : 18 valeurs manquantes


def test_valeurs_propres_somment_a_p(matrix):
    X, _ = matrix
    res = acp.pca_normed(X)
    assert res.eigenvalues.sum() == pytest.approx(15)


def test_identique_a_scikit_learn(matrix):
    X, _ = matrix
    res = acp.pca_normed(X)
    ref = PCA().fit(StandardScaler().fit_transform(X))
    np.testing.assert_allclose(res.explained / 100, ref.explained_variance_ratio_, atol=1e-10)


def test_composantes_orthogonales(matrix):
    X, _ = matrix
    res = acp.pca_normed(X)
    gram = res.scores.to_numpy().T @ res.scores.to_numpy() / len(X)
    np.testing.assert_allclose(gram, np.diag(res.eigenvalues), atol=1e-8)


def test_cos2_des_variables_somment_a_un(matrix):
    X, _ = matrix
    res = acp.pca_normed(X)
    np.testing.assert_allclose(res.var_cos2.sum(axis=1), 1.0, atol=1e-10)


def test_premier_axe_conforme_au_rapport(matrix):
    X, _ = matrix
    res = acp.pca_normed(X)
    assert res.eigenvalues[0] == pytest.approx(5.2, abs=0.05)     # rapport : ~5,2
    assert res.explained[0] == pytest.approx(34.5, abs=0.5)       # rapport : ~34,5 %
