"""
features.py — Construction des features pour le modèle Logit
==============================================================
Sélection, encodage et préparation des variables explicatives.
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# =============================================================================
# VARIABLES RETENUES POUR LE MODÈLE
# =============================================================================

# Variables catégorielles à encoder en dummies
CATEGORICAL_FEATURES = [
    "lum",              # Luminosité
    "atm",              # Conditions atmosphériques
    "agg",              # Agglomération (oui/non)
    "int",              # Type d'intersection
    "col",              # Type de collision
    "catr",             # Catégorie de route
    "surf",             # État de la surface
    "prof",             # Profil en long
    "plan",             # Tracé en plan
    "circ",             # Régime de circulation
    "situ",             # Situation de l'accident
    "catv",             # Sous-catégorie de moto
    "obs",              # Obstacle fixe
    "obsm",             # Obstacle mobile
    "choc",             # Point de choc initial
    "sexe",             # Sexe de l'usager
    "trajet",           # Motif du déplacement
    "secu1",            # Équipement de sécurité principal
    "saison",           # Saison (créée dans preprocessing)
    "periode_journee",  # Période de la journée
    "tranche_age",      # Tranche d'âge
]

# Variables numériques continues
NUMERIC_FEATURES = [
    "vma",   # Vitesse maximale autorisée
    "age",   # Âge de l'usager
    "heure", # Heure de l'accident
]

TARGET = "grave"


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sélectionne les colonnes pertinentes pour le modèle."""
    all_features = CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET]
    available = [c for c in all_features if c in df.columns]
    missing = [c for c in all_features if c not in df.columns]
    if missing:
        print(f"  [WARN] Colonnes manquantes ignorées: {missing}")
    return df[available].copy()


def encode_categorical(df: pd.DataFrame, 
                       drop_first: bool = True) -> pd.DataFrame:
    """
    Encode les variables catégorielles en dummies (one-hot encoding).
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame avec les features sélectionnées.
    drop_first : bool
        Si True, supprime la première catégorie (référence) pour éviter
        la multicolinéarité parfaite (nécessaire pour le Logit).
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec les dummies.
    """
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    
    # Convertir en catégorielles
    for col in cat_cols:
        df[col] = df[col].astype(str)
    
    # One-hot encoding
    df_encoded = pd.get_dummies(
        df, 
        columns=cat_cols, 
        drop_first=drop_first, 
        prefix_sep="_",
        dtype=int,
    )
    
    return df_encoded


def handle_feature_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Gestion des valeurs manquantes dans les features.
    - Numériques : imputation par la médiane
    - Catégorielles : déjà gérées par get_dummies (catégorie 'nan')
    """
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            median_val = df[col].median()
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                print(f"  Imputation {col}: {n_missing} NaN → médiane ({median_val})")
                df[col] = df[col].fillna(median_val)
    return df


def build_feature_matrix(df: pd.DataFrame) -> tuple:
    """
    Pipeline complet de construction des features.
    
    Returns
    -------
    X : pd.DataFrame
        Matrice des features encodées.
    y : pd.Series
        Variable cible binaire.
    feature_names : list[str]
        Noms des features.
    """
    print("\n" + "=" * 60)
    print("CONSTRUCTION DES FEATURES")
    print("=" * 60)
    
    # 1. Sélection
    print("\n1. Sélection des variables...")
    df_feat = select_features(df)
    print(f"   {len(df_feat.columns)} colonnes retenues")
    
    # 2. Gestion des NaN dans les numériques
    print("2. Imputation des valeurs manquantes (numériques)...")
    df_feat = handle_feature_missing(df_feat)
    
    # 3. Encodage One-Hot
    print("3. Encodage one-hot des catégorielles...")
    df_encoded = encode_categorical(df_feat, drop_first=True)
    
    # 4. Séparation X / y
    y = df_encoded[TARGET]
    X = df_encoded.drop(columns=[TARGET])
    
    # 5. Suppression colonnes avec NaN restants
    cols_with_nan = X.columns[X.isna().any()].tolist()
    if cols_with_nan:
        print(f"  Suppression de {len(cols_with_nan)} colonnes avec NaN restants")
        X = X.drop(columns=cols_with_nan)
    
    # 6. Suppression colonnes constantes
    constant_cols = [c for c in X.columns if X[c].nunique() <= 1]
    if constant_cols:
        print(f"  Suppression de {len(constant_cols)} colonnes constantes")
        X = X.drop(columns=constant_cols)
    
    feature_names = X.columns.tolist()
    print(f"\n=> Matrice finale: X={X.shape}, y={y.shape}")
    print(f"   {len(feature_names)} features")
    print(f"   Taux de graves dans y: {y.mean():.1%}")
    print("=" * 60)
    
    return X, y, feature_names


def get_feature_labels_mapping() -> dict:
    """Retourne un dictionnaire pour renommer les features en labels lisibles."""
    mapping = {}
    
    # Luminosité
    for code, label in config.LABELS_LUM.items():
        mapping[f"lum_{code}"] = f"Luminosité: {label}"
    
    # Atmosphère
    for code, label in config.LABELS_ATM.items():
        mapping[f"atm_{code}"] = f"Météo: {label}"
    
    # Agglomération
    for code, label in config.LABELS_AGG.items():
        mapping[f"agg_{code}"] = f"Lieu: {label}"
    
    # Intersection
    for code, label in config.LABELS_INT.items():
        mapping[f"int_{code}"] = f"Intersection: {label}"
    
    # Collision
    for code, label in config.LABELS_COL.items():
        mapping[f"col_{code}"] = f"Collision: {label}"
    
    # Route
    for code, label in config.LABELS_CATR.items():
        mapping[f"catr_{code}"] = f"Route: {label}"
    
    # Surface
    for code, label in config.LABELS_SURF.items():
        mapping[f"surf_{code}"] = f"Surface: {label}"
    
    # Profil
    for code, label in config.LABELS_PROF.items():
        mapping[f"prof_{code}"] = f"Profil: {label}"
    
    # Plan
    for code, label in config.LABELS_PLAN.items():
        mapping[f"plan_{code}"] = f"Tracé: {label}"
    
    # Sexe
    for code, label in config.LABELS_SEXE.items():
        mapping[f"sexe_{code}"] = f"Sexe: {label}"
    
    # Catégorie moto
    for code, label in config.LABELS_CATV_MOTO.items():
        mapping[f"catv_{code}"] = f"Véhicule: {label}"
    
    # Trajet
    for code, label in config.LABELS_TRAJET.items():
        mapping[f"trajet_{code}"] = f"Trajet: {label}"
    
    # Numériques
    mapping["vma"] = "Vitesse max autorisée (km/h)"
    mapping["age"] = "Âge de l'usager"
    mapping["heure"] = "Heure de l'accident"
    
    return mapping
