"""Chargement et nettoyage des deux jeux de données.

* Countries of the World (Kaggle, F. Leal, 2018) -> ACP
* Student Performance, cours de portugais (UCI, P. Cortez, 2008/2014) -> AFC / ACM
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Les 15 indicateurs quantitatifs retenus dans le rapport (colonne source -> libellé court)
ACP_VARIABLES = {
    "Population": "Population",
    "Area (sq. mi.)": "Superficie",
    "Pop. Density (per sq. mi.)": "Densité",
    "GDP ($ per capita)": "PIB/hab",
    "Literacy (%)": "Alphabétisation",
    "Infant mortality (per 1000 births)": "Mortalité infantile",
    "Phones (per 1000)": "Téléphones",
    "Birthrate": "Natalité",
    "Deathrate": "Mortalité",
    "Agriculture": "Agriculture",
    "Industry": "Industrie",
    "Service": "Services",
    "Net migration": "Migration nette",
    "Coastline (coast/area ratio)": "Littoral",
    "Arable (%)": "Terres arables",
}

REGIONS_FR = {
    "ASIA (EX. NEAR EAST)": "Asie (hors Proche-Orient)",
    "BALTICS": "Pays baltes",
    "C.W. OF IND. STATES": "CEI",
    "EASTERN EUROPE": "Europe de l'Est",
    "LATIN AMER. & CARIB": "Amérique latine et Caraïbes",
    "NEAR EAST": "Proche-Orient",
    "NORTHERN AFRICA": "Afrique du Nord",
    "NORTHERN AMERICA": "Amérique du Nord",
    "OCEANIA": "Océanie",
    "SUB-SAHARAN AFRICA": "Afrique subsaharienne",
    "WESTERN EUROPE": "Europe de l'Ouest",
}

MJOB_FR = {"at_home": "Au foyer", "health": "Santé", "other": "Autre",
           "services": "Services", "teacher": "Enseignante"}
FJOB_FR = {"at_home": "Au foyer", "health": "Santé", "other": "Autre",
           "services": "Services", "teacher": "Enseignant"}
REASON_FR = {"course": "Programme", "home": "Proximité", "other": "Autre raison",
             "reputation": "Réputation"}

MJOB_ORDER = ["Au foyer", "Santé", "Autre", "Services", "Enseignante"]
REASON_ORDER = ["Programme", "Proximité", "Autre raison", "Réputation"]


def load_countries(path: Path | None = None) -> pd.DataFrame:
    """Lit le CSV Kaggle : décimales avec virgule, espaces parasites dans les chaînes."""
    path = path or RAW / "countries_of_the_world.csv"
    df = pd.read_csv(path, decimal=",")
    df.columns = [c.strip() for c in df.columns]
    for col in ("Country", "Region"):
        df[col] = df[col].str.strip()
    df["Region_fr"] = df["Region"].map(REGIONS_FR)
    return df.set_index("Country")


def prepare_acp_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Matrice X (227 x 15) pour l'ACP.

    Les valeurs manquantes (jusqu'à 18 par variable, voir `missing`) sont imputées par la
    médiane de la variable : choix robuste aux distributions très asymétriques (PIB, population).
    Retourne (X, nombre de valeurs manquantes par variable avant imputation).
    """
    X = df[list(ACP_VARIABLES)].rename(columns=ACP_VARIABLES)
    missing = X.isna().sum()
    return X.fillna(X.median()), missing


def load_students(path: Path | None = None) -> pd.DataFrame:
    """Student Performance (cours de portugais, 649 élèves) avec libellés français."""
    path = path or RAW / "student-por.csv"
    df = pd.read_csv(path, sep=";")
    df["Mjob_fr"] = df["Mjob"].map(MJOB_FR)
    df["Fjob_fr"] = df["Fjob"].map(FJOB_FR)
    df["reason_fr"] = df["reason"].map(REASON_FR)
    return df
