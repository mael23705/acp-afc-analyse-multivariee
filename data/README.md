# Données

## `raw/countries_of_the_world.csv` (ACP)

- **Contenu** : 227 pays, 20 colonnes (région, population, superficie, densité, littoral, migration nette, mortalité infantile, PIB par habitant, alphabétisation, téléphones, répartition des terres, climat, natalité, mortalité, structure du PIB).
- **Source** : Fernando Leal, *Countries of the World*, Kaggle (2018) : <https://www.kaggle.com/datasets/fernandol/countries-of-the-world>. Données issues du CIA World Factbook (domaine public).
- **Particularités** : décimales avec virgule, espaces en fin de chaîne dans `Country` et `Region`, valeurs manquantes (voir ci-dessous). Les noms de pays sont en anglais.
- **Nettoyage** (`src/analyse_multivariee/data.py`) : suppression des espaces, conversion des décimales, sélection des 15 indicateurs quantitatifs, **imputation des valeurs manquantes par la médiane** (matrice résultante : `processed/pays_acp_matrice.csv`).

| Variable | Manquantes | Variable | Manquantes |
|---|---|---|---|
| Alphabétisation | 18 | Natalité | 3 |
| Industrie | 16 | Mortalité infantile | 3 |
| Agriculture | 15 | Migration nette | 3 |
| Services | 15 | Terres arables | 2 |
| Téléphones | 4 | PIB/hab. | 1 |
| Mortalité | 4 | Population, superficie, densité, littoral | 0 |

## `raw/student-por.csv` (AFC et ACM)

- **Contenu** : 649 élèves de deux écoles secondaires portugaises, 33 variables (démographie, famille, scolarité, notes) pour le cours de portugais.
- **Source** : P. Cortez et A. Silva (2008), *Student Performance*, UCI Machine Learning Repository : <https://archive.ics.uci.edu/dataset/320/student+performance>, DOI 10.24432/C5TG7T. **Licence CC BY 4.0** : attribution obligatoire (voir la référence ci-dessus).
- **Variables utilisées** : `Mjob` (métier de la mère), `Fjob` (métier du père), `reason` (raison du choix de l'école), `Medu` (niveau d'études de la mère, 0 à 4), `higher` (souhaite poursuivre des études supérieures).
- **Contrôle** : le croisement `Mjob × reason` calculé depuis ce fichier est identique au tableau de contingence du rapport d'origine (649 élèves ; `tests/test_afc.py`).
