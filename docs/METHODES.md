# Méthodes : explications détaillées

Ce document reprend la partie théorique du rapport d'origine et précise ce que fait le code de `src/analyse_multivariee/`. Les formules utilisent la syntaxe LaTeX rendue par GitHub.

## 1. Pourquoi des méthodes factorielles ?

Un tableau de plusieurs variables est difficile à lire. Les méthodes factorielles **résument** le tableau par quelques axes (« facteurs ») en perdant le moins d'information possible lors de la projection. Le choix de la méthode dépend du type de variables :

| Données | Méthode |
|---|---|
| Variables quantitatives | **ACP** (analyse en composantes principales) |
| Deux variables qualitatives (tableau de contingence) | **AFC** (analyse factorielle des correspondances) |
| Plus de deux variables qualitatives | **ACM** (analyse des correspondances multiples) |

## 2. ACP normée (`acp.py`)

**Données.** $X$ de taille $n \times p$ (ici 227 pays × 15 indicateurs). Les échelles sont très différentes (population en millions, taux en pourcentage) : on **centre et réduit** chaque variable, $z_{ij} = (x_{ij} - \bar{x}_j)/s_j$, de sorte que chaque variable pèse autant (« ACP normée »).

**Calcul.**

1. Matrice des corrélations $R = \frac{1}{n} Z^\top Z$ (taille $p \times p$).
2. Décomposition spectrale $R = U \Lambda U^\top$, avec $\Lambda = \mathrm{diag}(\lambda_1 \ge \dots \ge \lambda_p)$ et $U$ orthogonale (colonnes = axes principaux).
3. Composantes principales (coordonnées des individus) : $F = Z U$.

**Propriétés utiles.**

- $\mathrm{tr}(R) = \sum_k \lambda_k = p$ : la variance totale vaut $p$ en ACP normée. La part de variance de l'axe $k$ est $\lambda_k / p$.
- Les composantes sont non corrélées, de variance $\lambda_k$ : $\frac{1}{n} F^\top F = \Lambda$ (vérifié dans `tests/test_acp.py`).

**Outils d'interprétation.**

| Outil | Formule (code) | Lecture |
|---|---|---|
| Corrélation variable-axe | $\mathrm{cor}(x_j, F_k) = u_{jk}\sqrt{\lambda_k}$ | Position sur le cercle des corrélations ; flèche longue = bien représentée |
| cos² (variable) | $\mathrm{cor}^2$ | Qualité de représentation sur l'axe |
| Contribution (variable) | $100\, u_{jk}^2$ | Part de l'axe due à la variable ; moyenne $= 100/p$ |
| cos² (individu) | $F_{ik}^2 / \sum_l F_{il}^2$ | Qualité de projection du pays |
| Contribution (individu) | $100\, F_{ik}^2 / (n \lambda_k)$ | Poids du pays dans la construction de l'axe |

**Combien d'axes retenir ?**

- **Règle de Kaiser** : garder les axes de valeur propre $\lambda > 1$ (ils résument plus qu'une variable d'origine).
- **Éboulis** : repérer le « coude » de la courbe des valeurs propres.
- **Analyse parallèle de Horn** (extension) : on simule des données gaussiennes indépendantes de même taille $(n, p)$, on calcule leurs valeurs propres et on garde les axes dont la valeur propre dépasse le 95e centile du bruit.
- **Bootstrap** (extension) : on rééchantillonne les pays avec remise et on regarde la variabilité des $\lambda_k$.

## 3. AFC (`afc.py`)

**Données.** Tableau de contingence $N = (n_{ij})$, $I \times J$, effectif total $n$ ; $P = N/n$ ; marges $r_i = \sum_j p_{ij}$ et $c_j = \sum_i p_{ij}$ (les « profils moyens »).

**Test préalable.** Sans liaison entre les variables, l'AFC n'a pas de sens.

$$\chi^2 = \sum_{i,j} \frac{(n_{ij} - e_{ij})^2}{e_{ij}}, \qquad e_{ij} = \frac{n_{i\cdot}\, n_{\cdot j}}{n}, \qquad \text{ddl} = (I-1)(J-1)$$

- **V de Cramér** : $V = \sqrt{\chi^2 / (n \min(I-1, J-1))}$, entre 0 (aucune liaison) et 1. Repères usuels : < 0,1 très faible ; 0,1 à 0,3 faible à modérée ; > 0,3 forte.
- **Condition de validité** : effectifs théoriques $e_{ij} \ge 5$ (ici le minimum vaut 5,33).

**Profils.** Le profil de la ligne $i$ est la distribution $\left(p_{ij}/r_i\right)_j$. L'AFC visualise les écarts de ces profils au profil moyen $c$, avec la **distance du χ²** : $d^2(i, i') = \sum_j \frac{1}{c_j}\left(\frac{p_{ij}}{r_i} - \frac{p_{i'j}}{r_{i'}}\right)^2$.

**Calcul.**

1. Matrice des résidus standardisés $S = D_r^{-1/2}\,(P - r c^\top)\,D_c^{-1/2}$.
2. Décomposition en valeurs singulières $S = U \Sigma V^\top$ ; valeurs propres $\lambda_k = \sigma_k^2$.
3. Coordonnées principales : lignes $F = D_r^{-1/2} U \Sigma$, colonnes $G = D_c^{-1/2} V \Sigma$.

**Propriété clé.** L'inertie totale vaut $\sum_k \lambda_k = \chi^2 / n$ : décomposer l'inertie, c'est décomposer l'écart à l'indépendance (vérifié dans `tests/test_afc.py`). Le nombre d'axes non triviaux est $\min(I, J) - 1$ (ici 3).

**Lecture du plan factoriel.** Deux modalités proches (même type de variable) ont des profils semblables ; une ligne et une colonne proches indiquent une attraction (sur-représentation de leur croisement) ; une modalité près de l'origine a un profil proche de la moyenne. Les **cos²** (coordonnée² divisée par le carré de la distance du χ² au profil moyen) mesurent la qualité de représentation ; les **contributions** $100\, r_i F_{ik}^2/\lambda_k$ indiquent quelles modalités construisent l'axe.

> Dans le rapport, les cos² sont exprimés **dans le plan 1-2** (somme des deux axes = 1). Le dépôt fournit ceux-ci et ceux de l'espace complet (somme sur les 3 axes = 1) ; ils ne diffèrent que pour les modalités un peu portées par l'axe 3.

**Résidus standardisés ajustés** (extension) :

$$z_{ij} = \frac{n_{ij} - e_{ij}}{\sqrt{e_{ij}\,(1 - r_i)(1 - c_j)}} \;\sim\; \mathcal{N}(0,1) \text{ sous l'indépendance}$$

$|z_{ij}| > 1{,}96$ désigne une case significativement sur- ou sous-représentée (seuil de 5 %). Ils précisent *où* se situe la liaison que le χ² global détecte.

**Test de permutation** (extension). On permute aléatoirement les valeurs de la 2e variable entre les individus (ce qui détruit toute liaison), on recalcule le χ² à chaque permutation et on estime $p = \frac{1 + \#\{\chi^2_{\text{perm}} \ge \chi^2_{\text{obs}}\}}{1 + B}$ avec $B = 10\,000$. Aucune hypothèse sur la loi du χ² n'est nécessaire, ce qui le rend utile quand des effectifs théoriques sont petits.

## 4. ACM (`mca.py`)

L'ACM revient à faire une **AFC sur le tableau disjonctif complet** : une ligne par élève, une colonne 0/1 par modalité de chaque variable ($Q$ variables, $m$ modalités au total).

- **Inertie totale** : $m/Q - 1$ (ici $16/4 - 1 = 3$, vérifié dans les tests).
- **Taux d'inertie.** Les taux bruts $\lambda_k / \sum \lambda$ sont très pessimistes en ACM ; on utilise souvent la **correction de Benzécri** : pour $\lambda_k > 1/Q$, $\tilde\lambda_k = \left(\frac{Q}{Q-1}\right)^2 \left(\lambda_k - \frac{1}{Q}\right)^2$, rapportée à $\sum \tilde\lambda_k$. Cette correction est connue pour être *optimiste* : on affiche les deux.
- **Rapport de corrélation $\eta^2$** variable-axe : part de la variance de l'axe expliquée par la variable. Il indique quelles variables structurent chaque axe.

## 5. Classification (`clustering.py`)

- **CAH de Ward** sur les composantes principales retenues : à chaque étape, on fusionne les deux classes dont la fusion augmente le moins l'inertie intra-classe.
- **Silhouette** : pour chaque pays, $s = (b - a)/\max(a, b)$ où $a$ est la distance moyenne aux pays de sa classe et $b$ la distance moyenne à la classe la plus proche. Moyenne proche de 1 : classes nettes ; inférieure à 0,3 environ : structure faible.
- **Indice de Rand ajusté** (ARI) : accord entre deux partitions (CAH et k-means), 1 = identiques, 0 = accord dû au hasard.

## 6. Références

Lebart, Morineau et Piron (2000), *Statistique exploratoire multidimensionnelle* ; Benzécri (1973), *L'analyse des données, tome II* ; Jolliffe (2002), *Principal Component Analysis* ; Greenacre (2017), *Correspondence Analysis in Practice* ; Horn (1965), *Psychometrika* 30.
