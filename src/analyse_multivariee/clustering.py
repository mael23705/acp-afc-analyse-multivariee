"""Classification des pays sur les composantes principales (extension de l'ACP).

La conclusion du rapport recommandait de confirmer les groupes visuels du plan factoriel par une
classification ascendante hiérarchique (CAH) ou un k-means appliqué aux composantes retenues.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def ward_linkage(scores: np.ndarray) -> np.ndarray:
    return linkage(scores, method="ward")


def ward_labels(Z: np.ndarray, k: int) -> np.ndarray:
    return fcluster(Z, t=k, criterion="maxclust")


def silhouette_by_k(scores: np.ndarray, Z: np.ndarray, ks=range(2, 9)) -> pd.Series:
    """Silhouette moyenne de la partition de Ward pour chaque nombre de classes."""
    return pd.Series({k: silhouette_score(scores, ward_labels(Z, k)) for k in ks}, name="silhouette")


def kmeans_agreement(scores: np.ndarray, labels_ward: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, float]:
    """k-means (20 initialisations) et accord avec la CAH (indice de Rand ajusté : 1 = identiques)."""
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(scores)
    return km.labels_ + 1, float(adjusted_rand_score(labels_ward, km.labels_ + 1))


def cluster_profile(X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Médiane de chaque indicateur par classe (la médiane résiste aux valeurs extrêmes)."""
    return X.groupby(labels).median()
