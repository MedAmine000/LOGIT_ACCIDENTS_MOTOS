"""
Configuration du projet - Modèle Logit Accidents Motocyclettes
================================================================
Centralise tous les paramètres, chemins et constantes du projet.
"""

import os

# =============================================================================
# CHEMINS
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Statistiques")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
RAPPORT_DIR = os.path.join(BASE_DIR, "rapport")

# =============================================================================
# ANNÉES À CHARGER (on exclut 2020 - année COVID atypique)
# =============================================================================
YEARS = [2019, 2021, 2022, 2023, 2024]
EXCLUDED_YEARS = [2020]

# =============================================================================
# CATÉGORIES DE VÉHICULES MOTOCYCLETTES
# =============================================================================
MOTO_CATEGORIES = {
    2:  "Cyclomoteur ≤50cm³",
    30: "Scooter <50cm³",
    31: "Moto 50-125cm³",
    32: "Scooter 50-125cm³",
    33: "Moto >125cm³",
    34: "Scooter >125cm³",
}
MOTO_CATV_CODES = list(MOTO_CATEGORIES.keys())

# =============================================================================
# VARIABLE CIBLE
# =============================================================================
# grav: 1=Indemne, 2=Tué, 3=Blessé hospitalisé, 4=Blessé léger
GRAVE_CODES = [2, 3]  # Grave = Tué ou Blessé hospitalisé

# =============================================================================
# DICTIONNAIRES DE LABELS (pour les figures et le rapport)
# =============================================================================
LABELS_LUM = {
    1: "Plein jour",
    2: "Crépuscule/aube",
    3: "Nuit sans éclairage",
    4: "Nuit éclairage allumé",
    5: "Nuit éclairage éteint",
}

LABELS_ATM = {
    1: "Normale",
    2: "Pluie légère",
    3: "Pluie forte",
    4: "Neige/grêle",
    5: "Brouillard/fumée",
    6: "Vent fort/tempête",
    7: "Éblouissant",
    8: "Temps couvert",
    9: "Autre",
}

LABELS_AGG = {
    1: "Hors agglomération",
    2: "En agglomération",
}

LABELS_INT = {
    1: "Hors intersection",
    2: "Intersection en X",
    3: "Intersection en T",
    4: "Intersection en Y",
    5: "Intersection ≥5 branches",
    6: "Giratoire",
    7: "Place",
    8: "Passage à niveau",
    9: "Autre intersection",
}

LABELS_COL = {
    1: "2 véh. - frontal",
    2: "2 véh. - par l'arrière",
    3: "2 véh. - par le côté",
    4: "3+ véh. - en chaîne",
    5: "3+ véh. - multiples",
    6: "Autre collision",
    7: "Sans collision",
}

LABELS_CATR = {
    1: "Autoroute",
    2: "Route nationale",
    3: "Route départementale",
    4: "Voie communale",
    5: "Hors réseau public",
    6: "Parc stationnement",
    7: "Métropole urbaine",
    9: "Autre",
}

LABELS_SURF = {
    1: "Normale",
    2: "Mouillée",
    3: "Flaques",
    4: "Inondée",
    5: "Enneigée",
    6: "Boue",
    7: "Verglacée",
    8: "Corps gras",
    9: "Autre",
}

LABELS_PROF = {
    1: "Plat",
    2: "Pente",
    3: "Sommet de côte",
    4: "Bas de côte",
}

LABELS_PLAN = {
    1: "Rectiligne",
    2: "Courbe à gauche",
    3: "Courbe à droite",
    4: "En S",
}

LABELS_CIRC = {
    1: "Sens unique",
    2: "Bidirectionnelle",
    3: "Chaussées séparées",
    4: "Voies affectation variable",
}

LABELS_SITU = {
    1: "Sur chaussée",
    2: "Bande d'arrêt urgence",
    3: "Sur accotement",
    4: "Sur trottoir",
    5: "Piste cyclable",
    6: "Autre voie spéciale",
    8: "Autre",
}

LABELS_SEXE = {
    1: "Masculin",
    2: "Féminin",
}

LABELS_TRAJET = {
    0: "Non renseigné",
    1: "Domicile-travail",
    2: "Domicile-école",
    3: "Courses/achats",
    4: "Professionnel",
    5: "Promenade/loisirs",
    9: "Autre",
}

LABELS_CATV_MOTO = MOTO_CATEGORIES

LABELS_GRAV = {
    1: "Indemne",
    2: "Tué",
    3: "Blessé hospitalisé",
    4: "Blessé léger",
}

# =============================================================================
# COLONNES HARMONISÉES ATTENDUES APRÈS CHARGEMENT
# =============================================================================
RENAME_MAP_CARACT = {
    "Accident_Id": "Num_Acc",  # 2022 utilise Accident_Id
}

# Paramètres du modèle
RANDOM_STATE = 42
TEST_SIZE = 0.25
