"""
utils.py — Fonctions utilitaires
=================================
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def print_banner(text: str, char: str = "=", width: int = 60):
    """Affiche un bandeau décoratif."""
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}\n")


def describe_dataset(df: pd.DataFrame, name: str = "Dataset"):
    """Affiche un résumé descriptif du DataFrame."""
    print_banner(f"DESCRIPTION: {name}")
    print(f"Dimensions: {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    print(f"\nTypes de colonnes:")
    print(df.dtypes.value_counts().to_string())
    print(f"\nValeurs manquantes (top 10):")
    missing = df.isna().sum().sort_values(ascending=False)
    missing_pct = (missing / len(df) * 100).round(1)
    top_missing = pd.DataFrame({"n_missing": missing, "pct": missing_pct}).head(10)
    print(top_missing[top_missing["n_missing"] > 0].to_string())
    print()


def describe_target(df: pd.DataFrame):
    """Affiche la distribution de la variable cible."""
    if "grave" in df.columns and "grav" in df.columns:
        print_banner("DISTRIBUTION VARIABLE CIBLE")
        print("Gravité détaillée:")
        for code, label in config.LABELS_GRAV.items():
            n = (df["grav"] == code).sum()
            pct = n / len(df) * 100
            print(f"  {code} - {label:25s}: {n:>8,}  ({pct:.1f}%)")
        print(f"\nVariable binaire 'grave':")
        print(f"  0 - Non grave (indemne/léger): {(df['grave']==0).sum():>8,}  ({(df['grave']==0).mean():.1%})")
        print(f"  1 - Grave (tué/hospitalisé):   {(df['grave']==1).sum():>8,}  ({(df['grave']==1).mean():.1%})")


def describe_motorcycles(df: pd.DataFrame):
    """Affiche la distribution des types de motocyclettes."""
    if "catv" in df.columns:
        print_banner("TYPES DE MOTOCYCLETTES")
        for code, label in config.MOTO_CATEGORIES.items():
            n = (df["catv"] == code).sum()
            pct = n / len(df) * 100 if len(df) > 0 else 0
            # Taux de grave pour ce type
            grave_rate = df.loc[df["catv"] == code, "grave"].mean() * 100 if n > 0 else 0
            print(f"  {code:>2d} - {label:25s}: {n:>7,} ({pct:5.1f}%)  "
                  f"| Taux grave: {grave_rate:.1f}%")


def summary_by_year(df: pd.DataFrame):
    """Résumé des données par année."""
    if "annee" in df.columns:
        print_banner("RÉSUMÉ PAR ANNÉE")
        summary = df.groupby("annee").agg(
            n_accidents=("Num_Acc", "nunique"),
            n_usagers=("Num_Acc", "count"),
            taux_grave=("grave", "mean"),
        ).round(3)
        summary["taux_grave_pct"] = (summary["taux_grave"] * 100).round(1)
        print(summary.to_string())
