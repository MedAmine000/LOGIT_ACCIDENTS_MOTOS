# Rapport Final — Modèle Logit : Estimation de la Probabilité d'Accident Grave pour les Motocyclettes en France (2019–2024)

---

## 1. Introduction

### 1.1 Contexte général

En France, les motocyclistes représentent une catégorie d'usagers de la route particulièrement vulnérable. Bien qu'ils ne constituent qu'une faible part du trafic routier, ils sont impliqués de manière disproportionnée dans les accidents graves et mortels. Comprendre les facteurs qui augmentent ou diminuent le risque qu'un accident devienne grave est donc un enjeu majeur de sécurité routière.

Ce rapport présente les résultats d'une étude économétrique complète basée sur les **données officielles des accidents corporels de la circulation** publiées par l'Observatoire National Interministériel de la Sécurité Routière (ONISR).

### 1.2 Objectif de l'étude

L'objectif est de construire un **modèle de régression logistique (Logit)** qui estime la probabilité qu'un accident de motocyclette soit **grave** — c'est-à-dire entraîne un décès ou une hospitalisation — en fonction de facteurs observables tels que :

- Les conditions de circulation (luminosité, météo, état de la route)
- Les caractéristiques de l'infrastructure (type de route, vitesse autorisée, profil)
- Le type de véhicule deux-roues motorisé
- Le profil de l'usager (âge, sexe, motif du trajet, port d'équipement)
- Les circonstances de l'accident (type de collision, obstacle, manœuvre)

En termes formels, le modèle estime :

$$P(\text{grave} = 1 \mid X) = \frac{e^{X\beta}}{1 + e^{X\beta}} = \Lambda(X\beta)$$

Où **grave = 1** si l'usager est tué (grav = 2) ou blessé hospitalisé (grav = 3), et **grave = 0** s'il est indemne (grav = 1) ou blessé léger (grav = 4).

### 1.3 Données utilisées

| Élément | Détail |
|---------|--------|
| **Source** | Bases de données annuelles des accidents corporels — ONISR |
| **Années retenues** | 2019, 2021, 2022, 2023, 2024 |
| **Année exclue** | **2020** — année COVID-19 atypique (confinements, baisse du trafic) qui biaiserait les résultats |
| **4 tables fusionnées** | Caractéristiques, Lieux, Véhicules, Usagers |
| **Clé de jointure** | `Num_Acc` (identifiant accident) + `num_veh` (identifiant véhicule) |
| **Périmètre** | Usagers de véhicules deux-roues motorisés uniquement |

Les catégories de véhicules retenues sont :

| Code | Type de véhicule |
|------|-----------------|
| 2 | Cyclomoteur ≤ 50 cm³ |
| 30 | Scooter < 50 cm³ |
| 31 | Motocyclette 50–125 cm³ |
| 32 | Scooter 50–125 cm³ |
| 33 | Motocyclette > 125 cm³ |
| 34 | Scooter > 125 cm³ |

### 1.4 Traitements appliqués aux données brutes

Plusieurs harmonisations ont été nécessaires pour fusionner les fichiers sur 5 années :

- **Renommage** : en 2022, la colonne identifiant s'appelle `Accident_Id` au lieu de `Num_Acc` → on la renomme.
- **Colonne absente** : en 2019 et 2020, la table usagers ne contient pas `id_usager` → on l'ajoute (vide).
- **Caractères parasites** : les données contiennent des espaces insécables (`\xa0`, `Â`) dans les identifiants numériques → ils sont nettoyés.
- **Séparateur décimal** : les coordonnées GPS utilisent la virgule française → convertie en point.
- **Valeurs manquantes** : `-1`, `N/A`, `(1)` → remplacées par NaN.

---

## 2. Description de l'Échantillon

Après fusion des 4 tables et filtrage sur les véhicules de type motocyclette, l'échantillon contient :

| Indicateur | Valeur |
|-----------|--------|
| **Nombre total d'usagers moto** | **120 483** |
| **Nombre d'accidents distincts** | 89 538 |
| **Période couverte** | 2019 + 2021–2024 (5 ans) |
| **Nombre de variables** | 62 colonnes après enrichissement |

### 2.1 Distribution de la gravité

La variable `grav` de la base d'origine se décompose comme suit :

| Gravité | Effectif | Pourcentage |
|---------|----------|-------------|
| 1 — Indemne | 11 124 | 9,2 % |
| 2 — **Tué** | **4 343** | **3,6 %** |
| 3 — **Blessé hospitalisé** | **36 426** | **30,2 %** |
| 4 — Blessé léger | 68 553 | 56,9 % |

Après recodage en variable binaire :

| Variable cible `grave` | Effectif | Pourcentage |
|------------------------|----------|-------------|
| **0 — Non grave** (indemne + blessé léger) | 79 714 | **66,2 %** |
| **1 — Grave** (tué + hospitalisé) | 40 769 | **33,8 %** |

**Constat** : Plus d'un accident de motocyclette sur trois (33,8 %) aboutit à une issue grave. C'est un taux considérablement plus élevé que celui observé pour les voitures particulières, ce qui justifie pleinement l'attention portée à cette catégorie d'usagers.

![Distribution gravité](../figures/01_distribution_gravite.png)

### 2.2 Évolution annuelle

| Année | Accidents distincts | Usagers moto | Taux de gravité |
|-------|-------------------|--------------|-----------------|
| 2019 | 19 779 | 23 689 | 33,3 % |
| 2021 | 18 815 | 22 717 | 33,1 % |
| 2022 | 17 416 | 20 821 | 34,3 % |
| 2023 | 17 083 | 27 230 | 34,2 % |
| 2024 | 16 445 | 26 026 | 34,2 % |

**Interprétation** : Le nombre d'accidents distincts diminue progressivement entre 2019 et 2024 (de 19 779 à 16 445, soit **–16,8 %**). C'est une tendance positive. En revanche, le **taux de gravité reste stable autour de 33–34 %**, voire augmente légèrement à partir de 2022. Cela signifie que si les accidents sont moins nombreux, ceux qui surviennent sont proportionnellement aussi graves qu'avant. Autrement dit, les progrès portent davantage sur la prévention des accidents que sur la réduction de leur gravité quand ils se produisent.

![Évolution annuelle](../figures/02_evolution_annuelle.png)

### 2.3 Répartition par type de motocyclette

| Type | Effectif | Part | Taux de gravité |
|------|----------|------|-----------------|
| Moto > 125 cm³ | 48 409 | 40,2 % | **42,3 %** |
| Cyclomoteur ≤ 50 cm³ | 22 778 | 18,9 % | 37,3 % |
| Scooter < 50 cm³ | 18 216 | 15,1 % | **17,5 %** |
| Scooter 50–125 cm³ | 13 689 | 11,4 % | 22,1 % |
| Moto 50–125 cm³ | 10 758 | 8,9 % | 35,3 % |
| Scooter > 125 cm³ | 6 633 | 5,5 % | 26,5 % |

**Interprétation** : Les **motos de grosse cylindrée (> 125 cm³)** sont de loin les plus représentées (40 % des usagers moto accidentés) et présentent le taux de gravité le plus élevé : **42,3 %**. Cela s'explique par les vitesses plus élevées, l'usage plus fréquent hors agglomération et sur les routes départementales. À l'opposé, les **scooters < 50 cm³** ont le taux le plus faible (17,5 %), cohérent avec leur usage urbain à faible vitesse.

On observe un gradient clair : **plus la cylindrée est élevée, plus le taux de gravité augmente**.

![Types de moto](../figures/03_type_moto.png)

### 2.4 Analyse des facteurs de risque descriptifs

L'analyse croisée entre le taux de gravité et les principaux facteurs révèle :

- **Luminosité** : les accidents de nuit sans éclairage public sont les plus graves, tandis que le plein jour est la condition la moins risquée.
- **Conditions atmosphériques** : la pluie forte, le brouillard et les conditions éblouissantes augmentent le taux de gravité.
- **Localisation** : les accidents **hors agglomération** sont beaucoup plus graves que ceux en agglomération, du fait des vitesses plus élevées.
- **État de surface** : les surfaces verglacées ou avec corps gras sont associées à un sur-risque.
- **Type de collision** : les collisions frontales et les accidents sans collision (sorties de route, chutes) ont les taux de gravité les plus élevés.

![Facteurs de risque](../figures/04_facteurs_risque.png)

### 2.5 Âge et sexe

- **Par tranche d'âge** : le taux de gravité augmente nettement avec l'âge. Les usagers de plus de 55 ans ont les taux les plus élevés, tandis que les jeunes 18–24 ans ont un taux inférieur à la moyenne. Ce résultat, contre-intuitif en apparence, s'explique par la plus grande fragilité corporelle des personnes âgées face aux mêmes traumatismes.
- **Par sexe** : les hommes ont un taux de gravité significativement plus élevé que les femmes, ce qui peut refléter des comportements de conduite plus risqués (vitesse, dépassements) et l'usage de plus grosses cylindrées.

![Âge et sexe](../figures/05_age_sexe.png)

### 2.6 Analyse temporelle

- **Par heure** : les accidents surviennent principalement entre **8h et 19h** (heures de circulation active). Cependant, le **taux de gravité** est maximal entre **2h et 6h du matin**, période durant laquelle le trafic est faible mais les vitesses sont élevées, la visibilité réduite et la fatigue/alcool plus fréquentes.
- **Par saison** : l'été concentre davantage d'accidents (période de loisirs moto) mais les différences de gravité entre saisons restent modérées.

![Heure et période](../figures/06_heure_periode.png)

### 2.7 Vitesse maximale autorisée

Il existe une relation très nette entre la **vitesse maximale autorisée (VMA)** sur la voie et le taux de gravité. Les accidents sur des voies limitées à 90–130 km/h ont des taux de gravité considérablement plus élevés que ceux à 30 ou 50 km/h. Ce résultat est cohérent : l'énergie cinétique libérée lors d'un choc croît avec le carré de la vitesse.

![Vitesse max](../figures/07_vitesse_max.png)

---

## 3. Méthodologie du Modèle

### 3.1 Spécification formelle

Le modèle de régression logistique binaire (Logit) est défini par :

$$\ln\left(\frac{P(\text{grave}=1)}{1-P(\text{grave}=1)}\right) = \beta_0 + \sum_{j=1}^{p} \beta_j X_j$$

Le membre de gauche est le **log-odds** (logarithme du rapport de cotes). Les coefficients $\beta_j$ s'interprètent comme la variation du log-odds associée à une augmentation d'une unité de $X_j$, toutes choses égales par ailleurs. L'exponentielle du coefficient, $e^{\beta_j}$, donne l'**odds ratio** (rapport de cotes).

### 3.2 Variables explicatives retenues

Au total, **21 variables** catégorielles et **3 variables numériques** ont été incluses, produisant **138 features** après encodage one-hot.

| Catégorie | Variables | Description |
|-----------|-----------|-------------|
| **Temporel** | `heure`, `saison`, `periode_journee` | Heure de l'accident, saison, et période (matin pointe / journée / soir pointe / nuit) |
| **Environnement** | `lum`, `atm`, `surf` | Luminosité (5 niveaux), conditions météo (9 niveaux), état de surface (9 niveaux) |
| **Infrastructure** | `catr`, `prof`, `plan`, `circ`, `situ`, `int`, `vma` | Type de route, profil en long, tracé, régime circulation, intersection, vitesse max autorisée |
| **Véhicule** | `catv`, `obs`, `obsm`, `choc` | Sous-catégorie de moto, obstacle fixe/mobile, point de choc |
| **Usager** | `age`, `sexe`, `trajet`, `secu1`, `tranche_age` | Âge, sexe, motif du déplacement, équipement de sécurité principal, tranche d'âge |
| **Localisation** | `agg`, `col` | Agglomération/hors agglo, type de collision |

### 3.3 Traitements des données pour la modélisation

1. **Encodage one-hot** (drop_first = True) : chaque modalité d'une variable catégorielle est transformée en variable binaire 0/1, en supprimant la première modalité qui sert de **catégorie de référence**. Cela évite la multicolinéarité parfaite.
2. **Standardisation** : les variables numériques continues (`vma`, `age`, `heure`) sont centrées-réduites (moyenne = 0, écart-type = 1) pour faciliter la convergence de l'optimisation et rendre les coefficients comparables.
3. **Valeurs manquantes** : imputation par la médiane pour les numériques. Pour les catégorielles, la valeur manquante est traitée comme une modalité à part grâce au one-hot encoding.
4. **Déséquilibre des classes** : bien que le déséquilibre soit modéré (34 % de graves), on applique `class_weight='balanced'` dans scikit-learn, ce qui pondère inversement chaque classe selon sa fréquence. Cela évite que le modèle favorise systématiquement la classe majoritaire.

### 3.4 Estimation et validation

- **Méthode d'estimation** : Maximum de vraisemblance, optimisé avec l'algorithme BFGS (quasi-Newton).
- **Régularisation** : Pénalité L2 légère (C = 10, soit $\lambda = 0,1$) pour stabiliser les estimations numériquement sans trop contraindre les coefficients.
- **Split train/test** : 75 % pour l'entraînement (90 362 observations) et 25 % pour le test (30 121 observations), avec stratification pour que le taux de graves soit identique dans les deux.
- **Validation croisée** : 5-fold stratifiée sur l'ensemble complet.
- **Double estimation** : scikit-learn (pour les prédictions et la validation) + statsmodels (pour les p-values, intervalles de confiance et pseudo-R²).

---

## 4. Résultats du Modèle

### 4.1 Qualité globale de l'ajustement

| Métrique | Valeur | Interprétation |
|----------|--------|----------------|
| **Pseudo R² de McFadden** | **0,183** | Le modèle explique environ 18,3 % de la déviance. En sciences sociales, un pseudo-R² entre 0,2 et 0,4 est considéré comme un bon ajustement. Notre valeur est satisfaisante pour des données d'accidents, où la part aléatoire est importante. |
| **Log-vraisemblance** | –47 241 | Significativement meilleure que le modèle nul (–57 828), confirmée par un test LLR très significatif (p < 0,0001). |
| **AIC** | 94 760 | Critère d'information d'Akaike. |
| **BIC** | 96 068 | Critère bayésien. |

### 4.2 Capacité prédictive

| Métrique | Valeur | Interprétation |
|----------|--------|----------------|
| **ROC AUC** | **0,778** | Bonne capacité discriminante. Le modèle classe correctement un usager « grave » devant un usager « non grave » dans 77,8 % des paires. |
| **Accuracy** | **0,719** | 71,9 % des prédictions sont correctes. |
| **Precision (grave)** | **0,570** | Parmi les usagers prédits comme « graves », 57 % le sont réellement. |
| **Recall (grave)** | **0,688** | Le modèle détecte 68,8 % des usagers réellement graves. |
| **F1-score (grave)** | **0,624** | Moyenne harmonique entre precision et recall. |
| **Average Precision** | **0,635** | Résumé de la courbe Precision-Recall. |
| **Brier Score** | **0,191** | Mesure d'erreur de calibration (0 = parfait, 0,25 = modèle aléatoire). Notre valeur indique des probabilités bien calibrées. |
| **Log Loss** | **0,567** | Perte logarithmique. |

**Synthèse** : le modèle a une bonne capacité de discrimination (AUC = 0,778) et un bon compromis entre la capacité à détecter les cas graves (recall = 69 %) et la précision des alertes (precision = 57 %). Il est bien supérieur à un classifieur aléatoire.

### 4.3 Matrice de confusion

Sur les 30 121 observations de test :

|  | Prédit Non-Grave | Prédit Grave |
|--|------------------|--------------|
| **Réel Non-Grave** | **14 640** (vrais négatifs) | 5 289 (faux positifs) |
| **Réel Grave** | 3 177 (faux négatifs) | **7 015** (vrais positifs) |

- **Vrais positifs (7 015)** : usagers graves correctement identifiés par le modèle.
- **Faux négatifs (3 177)** : usagers graves manqués par le modèle — la principale marge d'amélioration.
- **Faux positifs (5 289)** : usagers non-graves classés à tort comme graves — un compromis acceptable dans un contexte de sécurité routière où il vaut mieux surestimer le risque.

![Matrice de confusion](../figures/08_confusion_matrix.png)

### 4.4 Courbe ROC

La courbe ROC illustre la relation entre la sensibilité (recall) et le taux de faux positifs pour différents seuils de classification. L'aire sous la courbe (AUC = 0,778) confirme que le modèle discrimine nettement mieux que le hasard (AUC = 0,5).

![Courbe ROC](../figures/09_roc_curve.png)

### 4.5 Courbe Precision-Recall

Cette courbe est particulièrement pertinente quand les classes sont déséquilibrées. L'Average Precision de 0,635 est bien supérieure à la prévalence de base (0,338), montrant que le modèle ajoute une réelle valeur prédictive.

![Precision-Recall](../figures/10_precision_recall.png)

### 4.6 Calibration du modèle

La courbe de calibration compare les probabilités prédites par le modèle aux fréquences réelles observées. Un modèle parfaitement calibré suit la diagonale. Notre modèle est **bien calibré** (Brier Score = 0,191), avec une légère tendance à surestimer les probabilités dans les tranches basses et à les sous-estimer dans les tranches hautes.

![Calibration](../figures/11_calibration.png)

### 4.7 Distribution des probabilités prédites

Le graphique montre que les distributions des probabilités prédites pour les deux classes (grave vs non grave) se chevauchent partiellement, ce qui est normal. On observe cependant un décalage clair vers la droite pour les cas graves, confirmant la capacité discriminante du modèle.

![Distribution probas](../figures/12_distribution_probas.png)

### 4.8 Validation croisée (5-fold)

La validation croisée 5-fold sur l'ensemble des données donne :

| Métrique | Moyenne | Écart-type |
|----------|---------|------------|
| **ROC AUC** | **0,779** | ± 0,003 |
| **F1-score** | **0,622** | ± 0,002 |

La très faible variance entre les folds (écart-type < 0,003) indique que le modèle est **très stable** et ne souffre pas de surapprentissage. Les performances sur le jeu de test sont cohérentes avec celles de la validation croisée.

![Validation croisée](../figures/15_validation_croisee.png)

---

## 5. Interprétation des Résultats — Facteurs Influençant la Gravité

### 5.1 Comprendre les odds ratios

L'**odds ratio** (OR) est la mesure clé d'interprétation d'un modèle Logit :

- **OR = 1** : le facteur n'a pas d'effet sur la probabilité d'accident grave.
- **OR > 1** : le facteur **augmente** le risque. Par exemple, OR = 1,89 signifie que le risque est multiplié par 1,89 (augmentation de 89 %).
- **OR < 1** : le facteur **diminue** le risque (facteur de protection). Par exemple, OR = 0,73 signifie que le risque est réduit de 27 %.

Un résultat est considéré **statistiquement significatif** quand la p-value est inférieure à 0,05 (seuil de 5 %).

### 5.2 Principaux facteurs de RISQUE (qui augmentent la gravité)

Le tableau ci-dessous présente les facteurs les plus importants qui **augmentent** significativement la probabilité que l'accident soit grave :

| Facteur | Odds Ratio | Effet marginal | p-value | Interprétation concrète |
|---------|-----------|----------------|---------|------------------------|
| **Route départementale** (vs autoroute) | **1,89** | +12,4 pp | < 0,001 | Un accident sur route départementale a presque **2 fois plus de chances** d'être grave que sur autoroute. Les départementales combinent vitesses élevées, routes étroites et absence de séparateur central. |
| **Trajet promenade/loisirs** (vs trajet autre) | **1,91** | +13,0 pp | < 0,001 | Les trajets de loisirs augmentent le risque de 91 %. Les motards en balade adoptent souvent une conduite plus dynamique, sur des routes sinueuses, avec parfois un groupe. |
| **Voie communale** (vs autoroute) | **1,59** | +9,2 pp | < 0,001 | Les voies communales, souvent en agglomération avec des intersections fréquentes, présentent un risque élevé. |
| **Trajet domicile-travail** (vs autre) | **1,54** | +8,5 pp | < 0,001 | Le trajet pendulaire, souvent effectué aux heures de pointe avec du stress et de la précipitation, augmente le risque. |
| **Route nationale** (vs autoroute) | **1,31** | +5,3 pp | < 0,001 | Les routes nationales sont plus dangereuses que les autoroutes, probablement à cause du trafic mixte et des intersections. |
| **Métropole urbaine** (vs autoroute) | **1,26** | +4,6 pp | < 0,001 | Les voies de métropole urbaine, avec un trafic dense et complexe, sont significativement risquées. |
| **Circulation bidirectionnelle** (vs sens unique) | **1,19** | +3,2 pp | < 0,001 | Le risque de collision frontale sur route à double sens augmente la gravité. |
| **Vitesse max autorisée** (+1 écart-type ≈ +25 km/h) | **1,18** | +3,6 pp | < 0,001 | Chaque augmentation de la VMA accroît significativement le risque. L'énergie cinétique est le facteur physique déterminant. |
| **Moto > 125 cm³** (vs cyclomoteur) | **1,08** | +1,4 pp | < 0,001 | Confirmant l'analyse descriptive : les grosses cylindrées sont plus dangereuses. |
| **Nuit** (vs journée) | coef = +0,10 | +2,0 pp | < 0,001 | Les accidents nocturnes sont significativement plus graves. |
| **Nuit sans éclairage** (vs plein jour) | coef = +0,08 | +1,5 pp | < 0,001 | C'est la condition d'éclairage la plus dangereuse. |

### 5.3 Principaux facteurs de PROTECTION (qui réduisent la gravité)

| Facteur | Odds Ratio | Effet marginal | p-value | Interprétation concrète |
|---------|-----------|----------------|---------|------------------------|
| **En agglomération** (vs hors agglo) | **0,73** | –5,7 pp | < 0,001 | Être en agglomération **réduit le risque de 27 %** par rapport à un accident hors agglomération. Les vitesses plus faibles et la proximité des secours expliquent cet effet protecteur. |
| **Casque** (secu1 = 2, port du casque) | **0,75** | –5,7 pp | < 0,001 | Le port du casque réduit la gravité de **25 %**. C'est l'un des facteurs de protection les plus significatifs et les plus importants. |
| **Scooter < 50 cm³** (vs cyclomoteur) | **0,82** | –3,8 pp | < 0,001 | Les petits scooters urbains sont associés à des accidents moins graves (vitesses faibles, environnement urbain). |
| **Ceinture attachée** (secu1 = 1, pour les rares cas applicables) | **0,78** | –4,6 pp | < 0,001 | L'utilisation d'un dispositif de retenue réduit la gravité. |
| **Équipement réfléchissant** (secu1 = 8) | **0,86** | –2,9 pp | < 0,001 | L'équipement réfléchissant/haute visibilité réduit significativement le risque de 14 %. |
| **Profil plat** (vs autre profil) | **0,57** | –9,1 pp | < 0,001 | Les routes plates sont moins dangereuses que les pentes, sommets de côte ou bas de côte. |
| **Circulation en sens unique** (vs bidirectionnelle) | coef = –0,10 | –1,8 pp | < 0,001 | L'absence de trafic en sens inverse réduit les risques de collision frontale. |
| **Tranche d'âge 25-34 ans** (vs 14-17 ans) | coef = –0,11 | –2,3 pp | < 0,001 | Les conducteurs de 25-34 ans ont un taux de gravité inférieur aux très jeunes, probablement grâce à une meilleure expérience de conduite. |
| **Collision par l'arrière** (vs frontal) | **0,69** | –3,3 pp | 0,020 | Les collisions par l'arrière sont moins graves que les frontales, car l'énergie d'impact est absorbée par la structure du véhicule heurtant. |
| **Obstacle mobile = piéton** | **0,73** | –6,7 pp | 0,034 | Les collisions avec un piéton (à faible vitesse relative) sont moins graves pour le motard que les collisions avec des obstacles fixes. |
| **Matin pointe** (vs journée) | coef = –0,05 | –0,9 pp | < 0,001 | Les accidents aux heures de pointe du matin sont légèrement moins graves, possiblement car les vitesses sont réduites par le trafic. |

### 5.4 Facteurs NON significatifs

Certains facteurs, bien qu'intuitifs, ne sont **pas statistiquement significatifs** dans notre modèle (p-value > 0,05) :

- **Sexe** : les coefficients sont très élevés mais avec des erreurs standard énormes (p > 0,20), probablement à cause de la quasi-séparation des données (très peu de femmes dans certaines catégories). Ce résultat est à interpréter avec prudence.
- **Type d'intersection** : aucune modalité n'est significative. Le type d'intersection seul n'influence pas la gravité — c'est plutôt la localisation (agglo/hors agglo) et la vitesse qui comptent.
- **Point de choc** : aucune modalité n'est significative, car l'information est probablement déjà capturée par le type de collision et l'obstacle.
- **Conditions météo** (prises individuellement) : les p-values sont toutes > 0,05 pour les modalités individuelles, mais le gradient des coefficients (fort pour "normale", plus faible pour "pluie forte") suggère un effet réel qui manque de puissance statistique une fois les autres variables contrôlées.

### 5.5 Effets marginaux moyens — Lecture en points de pourcentage

Les effets marginaux moyens (AME) sont plus intuitifs que les odds ratios car ils expriment directement la **variation de la probabilité** (en points de pourcentage) :

$$\text{AME}_j = \frac{1}{N} \sum_{i=1}^{N} \hat{\beta}_j \cdot \hat{P}_i \cdot (1 - \hat{P}_i)$$

Top 10 des effets marginaux les plus importants :

| Rang | Variable | Effet marginal | Interprétation |
|------|---------|---------------|----------------|
| 1 | Trajet promenade/loisirs | **+13,0 pp** | Un trajet loisirs augmente la probabilité de gravité de 13 points |
| 2 | Route départementale | **+12,4 pp** | Une départementale ajoute 12,4 points de risque |
| 3 | Trajet non renseigné | +10,2 pp | Souvent des accidents exceptionnels |
| 4 | Voie communale | +9,2 pp | Voie communale ajoute 9,2 points |
| 5 | Profil plat | **–9,1 pp** | Route plate réduit le risque de 9,1 points |
| 6 | Trajet domicile-travail | +8,5 pp | Pendulaire ajoute 8,5 points |
| 7 | Pente (profil) | –7,7 pp | Effet protecteur de la pente (vitesse réduite en montée ?) |
| 8 | Obstacle piéton | –6,7 pp | Collision avec piéton moins grave pour le motard |
| 9 | En agglomération | **–5,7 pp** | L'agglomération réduit le risque de 5,7 points |
| 10 | Port du casque | **–5,7 pp** | Le casque réduit le risque de 5,7 points |

![Odds Ratios](../figures/13_odds_ratios.png)

![Effets marginaux](../figures/14_effets_marginaux.png)

### 5.6 Corrélation entre variables

La matrice de corrélation montre que les features sont globalement peu corrélées entre elles, ce qui est bon pour un modèle Logit (peu de multicolinéarité). Les corrélations les plus notables sont entre les modalités d'une même variable d'origine (ce qui est mécanique) et entre agglomération et VMA (logiquement, la vitesse est plus basse en ville).

![Corrélation](../figures/16_correlation_matrix.png)

---

## 6. Synthèse et Conclusions

### 6.1 Ce que révèle le modèle

Le modèle Logit estimé sur 120 483 usagers de motocyclettes accidentés entre 2019 et 2024 (hors 2020) permet de dégager les conclusions suivantes :

1. **L'infrastructure routière est le facteur déterminant.** Les routes départementales, voies communales et nationales sont les plus dangereuses pour les motocyclistes. Les autoroutes, malgré les vitesses élevées, sont paradoxalement plus sûres grâce aux séparateurs centraux, à l'absence d'intersections et à la qualité de l'infrastructure.

2. **La vitesse est un facteur aggravant majeur.** Chaque augmentation de la vitesse maximale autorisée accroît significativement le risque de gravité. C'est le facteur physique le plus fondamental : l'énergie cinétique croît avec le carré de la vitesse.

3. **Le motif du trajet importe beaucoup.** Les trajets de promenade/loisirs présentent le plus fort sur-risque (+13 pp), loin devant le domicile-travail. Les conduites sportives, les routes sinueuses et le plaisir de conduite génèrent des prises de risque accrues.

4. **Les grosses cylindrées sont plus dangereuses.** Les motos > 125 cm³ cumulent vitesses élevées, poids important et utilisation hors agglomération.

5. **Le casque protège significativement.** Réduction de 25 % du risque de gravité, confirmant l'importance réglementaire de son port obligatoire.

6. **L'agglomération protège.** Être en zone urbaine réduit le risque de 27 %, grâce aux vitesses modérées, à la proximité des secours et à l'infrastructure mieux aménagée.

7. **La nuit aggrave les accidents.** La visibilité réduite et les conditions de conduite dégradées (fatigue, alcool) augmentent la gravité, surtout sans éclairage public.

### 6.2 Qualité du modèle

Le modèle présente un **bon pouvoir prédictif** (AUC = 0,778) et une **excellente stabilité** (validation croisée : AUC = 0,779 ± 0,003). Sa calibration est satisfaisante (Brier = 0,191), ce qui signifie que les probabilités produites sont fiables. Le pseudo-R² de McFadden (0,183) est dans la fourchette attendue pour des données d'accidents, où une part importante de la gravité dépend de facteurs non observables (vitesse réelle, angle exact de l'impact, état du conducteur).

### 6.3 Limites de l'étude

1. **Variables omises** : le modèle ne dispose pas de la vitesse réelle au moment de l'accident, du taux d'alcoolémie, de l'état de fatigue ou de l'expérience de conduite — des facteurs pourtant déterminants.
2. **Hypothèse de linéarité** : le Logit suppose une relation linéaire dans le log-odds, ce qui peut être restrictif pour certaines variables (ex: la relation entre âge et gravité n'est probablement pas strictement linéaire).
3. **Endogénéité potentielle** : certains facteurs sont potentiellement endogènes (ex: le non-port du casque peut être corrélé avec d'autres comportements à risque non observés).
4. **Qualité des données** : les valeurs manquantes sont non négligeables pour certaines variables (occutc 100 %, secu3 93 %, locp 48 %).

### 6.4 Pistes d'amélioration

- **Modèles non-linéaires** : tester des approches de type Random Forest ou XGBoost pour capturer des interactions complexes.
- **Interactions** : explorer les interactions entre variables (ex: nuit × hors agglomération × VMA élevée).
- **Variables spatiales** : intégrer des données géographiques plus fines (département, densité de population).
- **Analyse longitudinale** : exploiter la dimension temporelle pour détecter des tendances.
- **Modèle hiérarchique** : un modèle multi-niveaux (accidents/véhicules/usagers) pourrait mieux capturer la structure emboîtée des données.

---

## 7. Annexes

### 7.1 Structure du projet

```
projet/
├── config.py                     # Configuration centralisée et constantes
├── requirements.txt              # Dépendances Python
├── venv/                         # Environnement virtuel Python
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Chargement multi-années, harmonisation des colonnes
│   ├── preprocessing.py          # Nettoyage, filtrage motos, variable cible
│   ├── features.py               # Sélection et encodage des features
│   ├── model.py                  # Classe LogitModel (sklearn + statsmodels)
│   └── utils.py                  # Fonctions utilitaires d'affichage
├── scripts/
│   ├── 01_run_pipeline.py        # Pipeline complet : chargement → modèle
│   └── 02_generate_figures.py    # Génération de 16 figures
├── figures/                       # 16 visualisations en PNG
├── outputs/                       # Résultats exportés (CSV, JSON, PKL)
│   ├── metrics.json              # Métriques de performance
│   ├── odds_ratios.csv           # Odds ratios de chaque variable
│   ├── marginal_effects.csv      # Effets marginaux moyens
│   ├── statsmodels_summary.txt   # Résumé complet du modèle statsmodels
│   ├── dataset_moto_clean.csv    # Dataset nettoyé (120 483 lignes)
│   └── logit_model.pkl           # Modèle sérialisé
├── rapport/
│   └── rapport.md                # Ce rapport
└── Statistiques/                  # Données brutes ONISR (24 fichiers CSV)
```

### 7.2 Reproduction des résultats

```bash
# 1. Créer l'environnement virtuel
python -m venv venv
venv\Scripts\activate       # Windows

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Exécuter le pipeline complet
python scripts/01_run_pipeline.py

# 4. Générer les figures
python scripts/02_generate_figures.py
```

### 7.3 Liste des 16 figures produites

| # | Fichier | Contenu |
|---|---------|---------|
| 1 | `01_distribution_gravite.png` | Distribution de la gravité (détaillée + binaire) |
| 2 | `02_evolution_annuelle.png` | Évolution annuelle du nombre d'accidents et du taux de gravité |
| 3 | `03_type_moto.png` | Répartition et gravité par type de motocyclette |
| 4 | `04_facteurs_risque.png` | Taux de gravité selon 6 facteurs de risque |
| 5 | `05_age_sexe.png` | Gravité par tranche d'âge et par sexe |
| 6 | `06_heure_periode.png` | Distribution horaire et taux de gravité par heure |
| 7 | `07_vitesse_max.png` | Relation entre VMA et gravité |
| 8 | `08_confusion_matrix.png` | Matrice de confusion du modèle |
| 9 | `09_roc_curve.png` | Courbe ROC (AUC = 0,778) |
| 10 | `10_precision_recall.png` | Courbe Precision-Recall |
| 11 | `11_calibration.png` | Courbe de calibration |
| 12 | `12_distribution_probas.png` | Distribution des probabilités prédites |
| 13 | `13_odds_ratios.png` | Top 20 odds ratios (risque et protection) |
| 14 | `14_effets_marginaux.png` | Top 20 effets marginaux moyens |
| 15 | `15_validation_croisee.png` | Résultats de la validation croisée 5-fold |
| 16 | `16_correlation_matrix.png` | Matrice de corrélation des features |

### 7.4 Résumé complet du modèle statsmodels

Le résumé intégral du modèle (139 coefficients, p-values, intervalles de confiance) est disponible dans le fichier `outputs/statsmodels_summary.txt`.
