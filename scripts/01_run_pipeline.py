"""
01_run_pipeline.py — Script principal
=======================================
Exécute le pipeline complet :
  1. Chargement des données (2019, 2021-2024 — hors 2020)
  2. Fusion des 4 tables
  3. Prétraitement et filtrage motocyclettes
  4. Construction des features
  5. Estimation du modèle Logit
  6. Évaluation et sauvegarde des résultats

Usage:
    python scripts/01_run_pipeline.py
"""

import os
import sys
import warnings
import pickle

warnings.filterwarnings("ignore")

# Ajout du répertoire racine au path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import config
from src.data_loader import load_all_tables, merge_all_tables
from src.preprocessing import preprocess_pipeline
from src.features import build_feature_matrix
from src.model import LogitModel
from src.utils import (
    print_banner, describe_dataset, describe_target,
    describe_motorcycles, summary_by_year,
)


def main():
    print_banner("MODÈLE LOGIT — ACCIDENTS GRAVES MOTOCYCLETTES", char="*", width=65)
    print(f"Années chargées: {config.YEARS}")
    print(f"Années exclues:  {config.EXCLUDED_YEARS}")
    print(f"Catégories moto: {config.MOTO_CATV_CODES}")
    print(f"Codes gravité (grave=1): {config.GRAVE_CODES}")
    
    # =========================================================================
    # ÉTAPE 1 : CHARGEMENT DES DONNÉES
    # =========================================================================
    print_banner("ÉTAPE 1 : CHARGEMENT DES DONNÉES")
    tables = load_all_tables()
    
    # =========================================================================
    # ÉTAPE 2 : FUSION DES TABLES
    # =========================================================================
    print_banner("ÉTAPE 2 : FUSION DES TABLES")
    df_merged = merge_all_tables(tables)
    
    # Libérer la mémoire
    del tables
    
    # =========================================================================
    # ÉTAPE 3 : PRÉTRAITEMENT
    # =========================================================================
    print_banner("ÉTAPE 3 : PRÉTRAITEMENT")
    df_clean = preprocess_pipeline(df_merged)
    
    # Libérer la mémoire
    del df_merged
    
    # =========================================================================
    # ÉTAPE 3bis : EXPLORATION DESCRIPTIVE
    # =========================================================================
    print_banner("EXPLORATION DESCRIPTIVE")
    describe_dataset(df_clean, "Motocyclettes (nettoyé)")
    describe_target(df_clean)
    describe_motorcycles(df_clean)
    summary_by_year(df_clean)
    
    # Sauvegarder le dataset nettoyé
    clean_path = os.path.join(config.OUTPUTS_DIR, "dataset_moto_clean.csv")
    df_clean.to_csv(clean_path, index=False, sep=";")
    print(f"\nDataset nettoyé sauvegardé: {clean_path}")
    
    # =========================================================================
    # ÉTAPE 4 : CONSTRUCTION DES FEATURES
    # =========================================================================
    print_banner("ÉTAPE 4 : CONSTRUCTION DES FEATURES")
    X, y, feature_names = build_feature_matrix(df_clean)
    
    # =========================================================================
    # ÉTAPE 5 : MODÈLE LOGIT
    # =========================================================================
    print_banner("ÉTAPE 5 : MODÈLE LOGIT")
    model = LogitModel()
    results = model.run_full_pipeline(X, y)
    
    # Sauvegarder le modèle
    model_path = os.path.join(config.OUTPUTS_DIR, "logit_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({
            "sklearn_model": model.sklearn_model,
            "scaler": model.scaler,
            "feature_names": model.feature_names,
        }, f)
    print(f"\nModèle sauvegardé: {model_path}")
    
    # Sauvegarder aussi df_clean et le model complet pour les figures
    data_path = os.path.join(config.OUTPUTS_DIR, "df_clean_for_figures.pkl")
    with open(data_path, "wb") as f:
        pickle.dump(df_clean, f)
    
    model_full_path = os.path.join(config.OUTPUTS_DIR, "model_full.pkl")
    with open(model_full_path, "wb") as f:
        pickle.dump(model, f)
    
    print_banner("PIPELINE TERMINÉ AVEC SUCCÈS", char="*", width=65)
    
    return model, df_clean


if __name__ == "__main__":
    model, df_clean = main()
