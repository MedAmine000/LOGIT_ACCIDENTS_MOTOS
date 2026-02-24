"""
preprocessing.py — Nettoyage et filtrage des données motocyclettes
===================================================================
Convertit les types, filtre les motocyclettes, crée la variable cible,
et gère les valeurs manquantes.
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les colonnes qui doivent être numériques."""
    numeric_cols = [
        "jour", "mois", "an", "lum", "agg", "int", "atm", "col",
        "catr", "circ", "nbv", "vosp", "prof", "plan", "surf", "infra", "situ", "vma",
        "catv", "obs", "obsm", "choc", "manv", "motor", "occutc", "senc",
        "place", "catu", "grav", "sexe", "an_nais", "trajet",
        "secu1", "secu2", "secu3", "locp", "actp", "etatp",
        "annee",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Latitude / longitude : virgule française -> point
    for col in ["lat", "long"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    return df


def extract_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Extrait l'heure depuis la colonne 'hrmn' (format 'HH:MM')."""
    if "hrmn" in df.columns:
        df["heure"] = df["hrmn"].astype(str).str.split(":").str[0]
        df["heure"] = pd.to_numeric(df["heure"], errors="coerce")
    return df


def filter_motorcycles(df: pd.DataFrame) -> pd.DataFrame:
    """Filtre uniquement les véhicules de type motocyclette."""
    mask = df["catv"].isin(config.MOTO_CATV_CODES)
    df_moto = df[mask].copy()
    print(f"Filtrage motocyclettes: {len(df_moto):,} / {len(df):,} lignes "
          f"({100*len(df_moto)/len(df):.1f}%)")
    return df_moto


def create_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée la variable cible binaire 'grave'.
    grave = 1 si grav ∈ {2, 3} (Tué ou Blessé hospitalisé)
    grave = 0 si grav ∈ {1, 4} (Indemne ou Blessé léger)
    """
    df = df.dropna(subset=["grav"]).copy()
    df["grave"] = df["grav"].isin(config.GRAVE_CODES).astype(int)
    
    n_grave = df["grave"].sum()
    n_total = len(df)
    print(f"Variable cible 'grave': {n_grave:,} graves / {n_total:,} total "
          f"({100*n_grave/n_total:.1f}%)")
    return df


def compute_age(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule l'âge de l'usager à partir d'an_nais et annee."""
    if "an_nais" in df.columns and "annee" in df.columns:
        df["age"] = df["annee"] - df["an_nais"]
        # Filtrer les âges aberrants
        df.loc[(df["age"] < 14) | (df["age"] > 100), "age"] = np.nan
    return df


def create_age_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Crée des tranches d'âge."""
    bins = [14, 18, 25, 35, 45, 55, 65, 100]
    labels = ["14-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    if "age" in df.columns:
        df["tranche_age"] = pd.cut(df["age"], bins=bins, labels=labels, right=False)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Traitement des valeurs manquantes et codes spéciaux.
    -1, N/A, (1), vide → NaN pour les variables numériques.
    """
    # Remplacer -1 par NaN pour les variables où -1 = non renseigné
    cols_with_minus1 = ["nbv", "larrout", "pr", "pr1", "vosp", "secu1", "secu2", "secu3",
                        "locp", "actp", "etatp", "vma"]
    for col in cols_with_minus1:
        if col in df.columns:
            df.loc[df[col] == -1, col] = np.nan
    
    # Remplacer 0 par NaN pour les variables catégorielles où 0 = non renseigné
    cols_with_zero_missing = ["atm", "motor"]
    for col in cols_with_zero_missing:
        if col in df.columns:
            df.loc[df[col] == 0, col] = np.nan
    
    return df


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crée des variables temporelles supplémentaires."""
    if "heure" in df.columns:
        # Période de la journée
        conditions = [
            (df["heure"] >= 6) & (df["heure"] < 10),
            (df["heure"] >= 10) & (df["heure"] < 16),
            (df["heure"] >= 16) & (df["heure"] < 20),
            (df["heure"] >= 20) | (df["heure"] < 6),
        ]
        choices = ["matin_pointe", "journee", "soir_pointe", "nuit"]
        df["periode_journee"] = np.select(conditions, choices, default="inconnu")
    
    if "mois" in df.columns:
        # Saison
        conditions = [
            df["mois"].isin([12, 1, 2]),
            df["mois"].isin([3, 4, 5]),
            df["mois"].isin([6, 7, 8]),
            df["mois"].isin([9, 10, 11]),
        ]
        choices = ["hiver", "printemps", "ete", "automne"]
        df["saison"] = np.select(conditions, choices, default="inconnu")
    
    return df


def preprocess_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline complet de prétraitement.
    
    Étapes:
    1. Conversion des types numériques
    2. Extraction de l'heure
    3. Filtrage des motocyclettes
    4. Création de la variable cible
    5. Calcul de l'âge et tranches d'âge
    6. Gestion des valeurs manquantes
    7. Création de variables temporelles
    
    Returns
    -------
    pd.DataFrame
        DataFrame nettoyé et prêt pour la modélisation.
    """
    print("=" * 60)
    print("PIPELINE DE PRÉTRAITEMENT")
    print("=" * 60)
    
    print("\n1. Conversion des types numériques...")
    df = convert_numeric_columns(df)
    
    print("2. Extraction de l'heure...")
    df = extract_hour(df)
    
    print("3. Filtrage des motocyclettes...")
    df = filter_motorcycles(df)
    
    print("4. Création de la variable cible 'grave'...")
    df = create_target_variable(df)
    
    print("5. Calcul de l'âge...")
    df = compute_age(df)
    df = create_age_groups(df)
    
    print("6. Gestion des valeurs manquantes...")
    df = handle_missing_values(df)
    
    print("7. Création des variables temporelles...")
    df = create_time_features(df)
    
    print(f"\n=> Dataset final: {len(df):,} lignes × {len(df.columns)} colonnes")
    print(f"   Taux d'accidents graves: {df['grave'].mean():.1%}")
    print("=" * 60)
    
    return df
