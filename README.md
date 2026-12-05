# Analyse multivariée : ACP et AFC (puis CAH et ACM)

Projet de statistique exploratoire en **Python** : une **ACP normée** sur 227 pays décrits par 15 indicateurs socio-économiques, et une **AFC** sur 649 élèves portugais (métier de la mère × raison du choix de l'école). Les deux méthodes sont **recodées à la main** (décomposition spectrale, SVD) puis **vérifiées** contre scikit-learn et contre les résultats du rapport d'origine. Deux extensions complètent le travail initial : une **classification des pays** (CAH de Ward) et des **tests de robustesse + une ACM** sur les données scolaires.

> *English summary:* from-scratch PCA and correspondence analysis in Python on two public datasets (227 countries × 15 indicators; 649 students), validated against scikit-learn and a course report, extended with hierarchical clustering, permutation tests, bootstrap and multiple correspondence analysis. 14 unit tests.

Projet né d'un cours d'analyse des données (méthodes factorielles), réalisé à l'origine en binôme sous forme de rapport de 12 pages et de présentation orale. Le code reproductible et les extensions (sections 5 et 6) ont été ajoutés ensuite dans ce dépôt.

## 1. Résultats en bref

| | Résultat | Où |
|---|---|---|
| **ACP, axe 1 (34,8 % de la variance)** | Axe « niveau de développement » : mortalité infantile, natalité et part de l'agriculture d'un côté ; téléphones, PIB/hab., alphabétisation et services de l'autre | § 3 |
| **ACP, axe 2 (11,8 %)** | Axe « taille » : grands pays (superficie, population, industrie) contre petits territoires littoraux et denses | § 3 |
| **AFC, liaison métier de la mère × raison du choix** | Significative mais faible : χ² = 29,70 ; ddl = 12 ; **p = 0,0031** ; **V de Cramér = 0,124** | § 4 |
| **AFC, deux axes** | 74,96 % + 23,78 % = **98,74 %** de l'inertie ; l'axe 1 oppose *Programme* à *Réputation* | § 4 |
| **Extension ACP** | 5 axes au-dessus du bruit (et non 4) ; typologie des pays en 4 classes, structure continue plutôt que groupes nets | § 5 |
| **Extension AFC** | Liaison confirmée par permutation (p ≈ 0,003) ; effet du niveau d'études de la mère, pas du métier du père ; ACM : un axe « capital parental » | § 6 |

## 2. Données

| Jeu de données | Taille | Utilisation | Source |
|---|---|---|---|
| *Countries of the World* | 227 pays × 20 colonnes (15 retenues) | ACP | F. Leal, Kaggle, 2018 (données du CIA World Factbook, domaine public) |
| *Student Performance* (cours de portugais) | 649 élèves × 33 colonnes | AFC, ACM | P. Cortez et A. Silva, UCI Machine Learning Repository, 2008 (licence CC BY 4.0) |

Détails, nettoyage et licences : [`data/README.md`](data/README.md). Les 15 indicateurs de l'ACP : population, superficie, densité, PIB/hab., alphabétisation, mortalité infantile, téléphones, natalité, mortalité, part de l'agriculture, de l'industrie et des services dans le PIB, migration nette, littoral, terres arables.

**Valeurs manquantes (ACP).** De 1 (PIB/hab.) à 18 (alphabétisation) valeurs manquantes par variable, imputées par la **médiane**. Le résultat ne dépend pas de ce choix : moyenne et suppression des pays incomplets (n = 194) donnent la même structure (axe 1 entre 34,6 % et 35,8 %, 5 axes retenus dans les trois cas, voir `results/ext_acp_sensibilite_imputation.csv`).

## 3. Partie I : ACP normée (227 pays, 15 indicateurs)

**Méthode.** Variables centrées-réduites, matrice des corrélations R = Z'Z/n, valeurs propres et vecteurs propres de R (voir [`docs/METHODES.md`](docs/METHODES.md)). Code : [`src/analyse_multivariee/acp.py`](src/analyse_multivariee/acp.py).

| Axe | Valeur propre | Variance (%) | Cumul (%) |
|---|---|---|---|
| PC1 | 5,22 | 34,8 | 34,8 |
| PC2 | 1,77 | 11,8 | 46,6 |
| PC3 | 1,44 | 9,6 | 56,2 |
| PC4 | 1,29 | 8,6 | 64,8 |
| PC5 | 1,20 | 8,0 | 72,8 |
| PC6 | 0,92 | 6,2 | 78,9 |

![Éboulis](figures/acp_01_eboulis.png)

**Axe 1 : le niveau de développement.** Corrélations avec PC1 : mortalité infantile +0,91, natalité +0,88, agriculture +0,80 ; téléphones −0,85, PIB/hab. −0,79, alphabétisation −0,79, services −0,76. Les six variables les plus contributrices (mortalité infantile, natalité, téléphones, agriculture, alphabétisation, PIB/hab.) expliquent à elles seules 80,6 % de l'axe. À droite se trouvent le Liberia, la Sierra Leone, la Somalie, l'Angola et le Niger ; à gauche les Îles Caïmans, les Bermudes, Macao, le Luxembourg et Monaco.

**Axe 2 : la taille du pays.** Industrie (−0,70), superficie (−0,59) et population (−0,58) s'opposent au littoral (+0,46), aux services (+0,35) et à la densité (+0,33). La Chine, l'Inde, la Russie et les États-Unis ressortent en bas ; les petits territoires (Macao, Monaco, Micronésie) en haut.

![Cercle des corrélations](figures/acp_02_cercle_correlations.png)

![Projection des pays](figures/acp_03_projection_pays.png)

**Lecture.** L'Europe de l'Ouest et l'Amérique du Nord se regroupent du côté « développement avancé », l'Afrique subsaharienne du côté opposé. Les pays d'Asie sont dispersés tout le long de l'axe 1 (Macao à gauche, Afghanistan à droite), ce qui reflète leur hétérogénéité. Les contributions, les cos² et les coordonnées de tous les pays sont dans `results/acp_*.csv`.

## 4. Partie II : AFC (métier de la mère × raison du choix de l'école)

Le croisement 5 × 4 (649 élèves) a été choisi car un croisement de type *Mjob × higher* (2 colonnes) ne produirait qu'un seul axe, dégénéré.

| Mjob \ reason | Programme | Proximité | Autre raison | Réputation | Total |
|---|---|---|---|---|---|
| Au foyer | 76 | 23 | 20 | 16 | 135 |
| Santé | 14 | 9 | 7 | 18 | 48 |
| Autre | 106 | 70 | 24 | 58 | 258 |
| Services | 55 | 29 | 15 | 37 | 136 |
| Enseignante | 34 | 18 | 6 | 14 | 72 |
| **Total** | 285 | 149 | 72 | 143 | 649 |

**Test d'indépendance.** χ² = 29,70, 12 ddl, p = 0,0031, V de Cramér = 0,124 ; effectif théorique minimal 5,33 (> 5, le test est valide). La liaison existe mais reste faible à modérée : le métier de la mère n'explique qu'une petite part du choix de l'école.

**Quelles cases portent la liaison ?** Les résidus standardisés ajustés (|z| > 1,96 : écart significatif à 5 %) répondent précisément :

![Résidus standardisés](figures/afc_01_residus_standardises.png)

- Mère **au foyer** : sur-représentation du choix *Programme* (z = +3,26 ; 56,3 % contre 43,9 % en moyenne) et sous-représentation de *Réputation* (z = −3,21 ; 11,9 % contre 22,0 %).
- Mère dans la **santé** : *Réputation* sur-représentée (z = +2,69 ; 37,5 %) et *Programme* sous-représenté (z = −2,14).
- Mère « **autre** » : légère sur-représentation de *Proximité* (z = +2,05).
- *Services* et *Enseignante* : aucune case significative.

**Plan factoriel.** Valeurs propres 0,0343 / 0,0109 / 0,0006 ; inertie totale 0,0458 (= χ²/n, vérifié dans les tests) ; axes 1 et 2 : 74,96 % et 23,78 %, soit **98,74 %**.

![Plan factoriel AFC](figures/afc_02_plan_factoriel.png)

- **Axe 1 (75 %) : *Programme* contre *Réputation*.** *Au foyer* (−0,32) et *Programme* (−0,17) d'un côté ; *Santé* (+0,35) et *Réputation* (+0,30) de l'autre.
- **Axe 2 (24 %) : *Proximité* contre *Autre raison*.** *Proximité* (+0,16) et *Enseignante* / *Autre* en haut ; *Autre raison* (−0,19) et *Santé* (−0,24) en bas.

Les coordonnées, les cos² (dans le plan 1-2, comme dans le rapport, et dans l'espace complet) et les contributions sont dans `results/afc_modalites.csv`.

**Précautions.** Une association statistique n'est pas une relation causale : le métier de la mère est probablement un indicateur de milieu social plus large. Les deux écoles étudiées ne sont pas représentatives du Portugal, et la ligne *Santé* ne compte que 48 élèves.

## 5. Extension A : combien d'axes, et quelle typologie des pays ?

*Le rapport recommandait de confirmer les groupes visuels par une classification. Cette section le fait, et teste d'abord la solidité du nombre d'axes retenus.*

**Nombre d'axes.** Cinq valeurs propres dépassent 1 (règle de Kaiser). Deux contrôles indépendants :

- **Analyse parallèle de Horn** (seuil = 95e centile des valeurs propres de données aléatoires de même taille) : 5 axes au-dessus du bruit, mais le 5e de justesse (1,198 contre un seuil de 1,192).
- **Bootstrap** (1 000 rééchantillonnages de pays) : P(λ₅ > 1) = 0,98 ; P(λ₆ > 1) = 0,14.

![Stabilité des valeurs propres](figures/ext_acp_01_stabilite_valeurs_propres.png)

Conclusion : les 4 premiers axes sont nets, le 5e est limite. Pour l'interprétation, le plan 1-2 reste le plus lisible.

**Classification ascendante hiérarchique (Ward) sur les 5 premières composantes.** La silhouette moyenne est la plus haute pour k = 2 (0,28), valeur trop grossière pour être informative ; k = 4 est le maximum local suivant (0,25). Les silhouettes restent **inférieures à 0,30**, ce qui indique une structure **plutôt continue que séparée en groupes nets**. L'accord de la CAH avec un k-means est partiel (indice de Rand ajusté = 0,35) : la partition est une aide à la lecture, pas une vérité.

| Classe | Effectif | PIB/hab. médian ($) | Mortalité infantile médiane (‰) | Natalité médiane (‰) | Composition |
|---|---|---|---|---|---|
| 1. Géants continentaux | 7 | 8 900 | 15,4 | 13,2 | Australie, Brésil, Canada, Chine, Inde, Russie, États-Unis (classe de taille plus que de développement) |
| 2. Développement élevé ou intermédiaire supérieur | 112 | 12 650 | 8,5 | 13,1 | Europe de l'Ouest (28), Amérique latine (31), Europe de l'Est (12), Océanie (11)... |
| 3. Faible développement | 38 | 1 150 | 90,9 | 39,4 | 30 pays d'Afrique subsaharienne, 7 d'Asie, 1 d'Amérique latine |
| 4. Développement intermédiaire | 70 | 3 800 | 35,6 | 24,6 | Afrique subsaharienne (18), Amérique latine (12), Asie (12), Océanie (9)... |

![Classes de la CAH](figures/ext_acp_03_classes_plan.png)

**Indice synthétique.** Le rapport suggérait de construire un indicateur composite. Le score sur PC1 (signe inversé pour que « plus haut = plus développé ») est fortement corrélé aux indicateurs usuels (Spearman : téléphones 0,95 ; PIB/hab. 0,90 ; alphabétisation 0,74 ; mortalité infantile −0,95). Classement complet : `results/ext_acp_indice_pc1.csv`. Limite : il hérite des valeurs imputées et mélange des variables de natures différentes ; il sert à ordonner, pas à mesurer.

**Pays atypiques** (distance au centre du plan 1-2) : Chine, Liberia, Macao, Sierra Leone, Somalie (`results/ext_acp_pays_atypiques.csv`).

## 6. Extension B : la liaison est-elle robuste ? Que dit l'ensemble du milieu familial ?

**Test de permutation.** On permute au hasard 10 000 fois la raison du choix entre les élèves, ce qui détruit toute liaison, et on compare le χ² observé à cette distribution : **p = 0,0030**, en accord avec le test asymptotique (0,0031). Le résultat ne dépend donc pas de l'approximation du χ². L'intervalle de confiance bootstrap à 95 % du V de Cramér est [0,105 ; 0,187] (approximatif : le V est biaisé à la hausse sur de petits effectifs).

![Test de permutation](figures/ext_afc_01_permutation.png)

**Autres croisements suggérés dans le rapport** (avec la raison du choix de l'école) :

| Croisement | χ² (12 ddl) | p asymptotique | p permutation | V | Effectif théorique min. |
|---|---|---|---|---|---|
| Métier de la mère | 29,70 | 0,0031 | 0,0026 (*) | 0,124 | 5,33 |
| Métier du père | 20,11 | 0,065 | 0,064 | 0,102 | 2,55 |
| Niveau d'études de la mère (0 à 4) | 23,98 | 0,021 | 0,020 | 0,111 | 0,67 |

(*) 5 000 permutations dans ce tableau, 10 000 pour le résultat principal ci-dessus.

Le métier du père n'est **pas** significativement lié à la raison du choix (au seuil de 5 %), alors que le métier et le niveau d'études de la mère le sont. Pour le niveau d'études, des effectifs théoriques inférieurs à 5 rendent le test asymptotique peu fiable ; le test de permutation, lui, ne dépend pas de cette hypothèse et conclut dans le même sens. Par ailleurs, les métiers des deux parents sont fortement liés entre eux (V = 0,23, χ² = 134), ce qui complique toute lecture « causale » du métier de la mère seul.

**ACM (analyse des correspondances multiples)** sur quatre variables à la fois : métier de la mère, métier du père, raison du choix, souhait de poursuivre des études supérieures (`higher`).

![Plan ACM](figures/ext_afc_02_acm_plan.png)

- Taux d'inertie corrigés de Benzécri : **58,5 %** (axe 1), 20,0 % (axe 2), 15,5 % (axe 3). La correction est connue pour être optimiste ; l'inertie brute n'est que de 12,5 % sur l'axe 1, ce qui signale une structure modérée.
- **L'axe 1 est un axe de « capital parental »** : il est porté par le métier de la mère (η² = 0,56), celui du père (0,45) et le projet d'études supérieures (0,29). D'un côté, parents au foyer et élèves qui ne visent pas le supérieur (69 élèves sur 649) ; de l'autre, parents dans la santé ou l'enseignement.
- La raison du choix de l'école est moins liée à cet axe (η² = 0,21) : on y retrouve toutefois l'opposition de l'AFC, avec *Réputation* du côté des parents de professions de santé et d'enseignement et *Programme* du côté opposé.

## 7. Limites

- **Imputation et millésime.** Jusqu'à 8 % des valeurs d'une variable (alphabétisation : 18 pays sur 227) sont imputées. Les chiffres du jeu *Countries of the World* reprennent le World Factbook avec un millésime non précisé et vraisemblablement ancien. À ne pas utiliser pour des conclusions d'actualité.
- **Interprétation des axes.** Les axes sont des constructions mathématiques ; les étiquettes « développement » et « taille » sont des lectures, pas des mesures.
- **Typologie.** Silhouettes faibles et accord partiel avec k-means : la classification décrit un continuum.
- **AFC.** Données observationnelles de deux écoles ; V = 0,12 (liaison faible).
- **Écart avec le rapport d'origine** : voir section suivante.

## 8. Reproductibilité et écarts avec le rapport d'origine

Le dépôt **recalcule** tout depuis les données brutes. Comparaison avec le rapport :

| | Rapport | Ce dépôt |
|---|---|---|
| AFC : χ², ddl, p, V | 29,7017 ; 12 ; 0,0031 ; 0,1235 | identiques |
| AFC : valeurs propres, inertie, coordonnées | 0,0343 / 0,0109 ; 74,96 % / 23,78 % | identiques (4 décimales) |
| ACP : λ₁, variance de PC1 | ≈ 5,2 ; ≈ 34,5 % | 5,22 ; 34,8 % |
| ACP : λ₂, λ₃, λ₄ | ≈ 2,1 ; ≈ 1,8 ; ≈ 1,2 (donnés avec « ~ ») | 1,77 ; 1,44 ; 1,29 |
| ACP : nombre d'axes de Kaiser | 4 | **5** (λ₅ = 1,20) |

Pour l'ACP, seul le premier axe est retrouvé à l'identique. Les valeurs du rapport pour PC2 à PC4 étaient présentées comme approximatives et ne sont pas retrouvées par le calcul sur les 15 variables listées (quel que soit le traitement des manquantes, voir § 2). **Le calcul de ce dépôt fait foi.** Les conclusions qualitatives du rapport (axe 1 = développement, fracture Nord-Sud, plan 1-2 lisible) sont inchangées.

## 9. Reproduire les résultats

```bash
git clone <url-du-dépôt>
cd acp-afc-analyse-multivariee
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_all.py        # recalcule tous les tableaux (results/) et figures (figures/)
python -m pytest -q tests        # 14 tests : conformité à scikit-learn et au rapport
```

Python ≥ 3.10. Tous les tirages aléatoires (analyse parallèle, bootstrap, permutations, k-means) utilisent des graines fixées.

## 10. Structure du dépôt

```
├── data/
│   ├── raw/                  # fichiers sources inchangés
│   ├── processed/            # matrice ACP (après imputation), tableau de contingence
│   └── README.md             # sources, licences, nettoyage
├── src/analyse_multivariee/
│   ├── data.py               # chargement et nettoyage
│   ├── acp.py                # ACP normée, analyse parallèle, bootstrap
│   ├── afc.py                # AFC, test du χ², résidus, permutation
│   ├── mca.py                # ACM (tableau disjonctif, correction de Benzécri)
│   ├── clustering.py         # CAH de Ward, silhouette, k-means
│   └── plots.py              # figures
├── scripts/                  # 01_acp, 02_afc, 03_extension_acp, 04_extension_afc, run_all
├── tests/                    # 14 tests (pytest)
├── results/                  # tableaux CSV et résumés JSON
├── figures/                  # 10 figures PNG
└── docs/METHODES.md          # explication détaillée des méthodes
```

## 11. Références

- Leal, F. (2018). *Countries of the World*. Kaggle. <https://www.kaggle.com/datasets/fernandol/countries-of-the-world>
- Cortez, P. et Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance*. FUBUTEC 2008. DOI : 10.24432/C5TG7T
- Lebart, L., Morineau, A., Piron, M. (2000). *Statistique exploratoire multidimensionnelle*. Dunod.
- Benzécri, J.-P. (1973). *L'analyse des données, tome II : l'analyse des correspondances*. Dunod.
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2e éd.). Springer.
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika*, 30, 179-185.
- Greenacre, M. (2017). *Correspondence Analysis in Practice* (3e éd.). CRC Press.

## Auteur et licence

Maël Assontia Songi. Code sous licence MIT ([`LICENSE`](LICENSE)). Les données conservent leur licence d'origine (voir [`data/README.md`](data/README.md)).
