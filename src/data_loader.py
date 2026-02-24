"""
data_loader.py — Chargement et fusion des données multi-années
================================================================
Gère les différences de colonnes entre les années et produit
des DataFrames harmonisés prêts pour le prétraitement.
"""

import os
import pandas as pd
import numpy as np
from typing import List, Dict, Optional

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def _read_csv_safe(filepath: str) -> pd.DataFrame:
    """Lecture d'un CSV avec gestion du séparateur ';' et des guillemets."""
    df = pd.read_csv(
        filepath,
        sep=";",
        encoding="utf-8",
        quotechar='"',
        dtype=str,         # Tout en string d'abord pour éviter les erreurs
        low_memory=False,
    )
    # Nettoyage des espaces insécables (Â\xa0) et espaces dans les valeurs
    for col in df.columns:
        df[col] = df[col].str.replace("\xa0", "", regex=False)
        df[col] = df[col].str.replace("Â", "", regex=False)
        df[col] = df[col].str.strip()
    return df


def load_table(table_name: str, years: Optional[List[int]] = None) -> pd.DataFrame:
    """
    Charge et concatène une table pour les années spécifiées.
    
    Parameters
    ----------
    table_name : str
        Nom de la table ('caracteristiques', 'lieux', 'vehicules', 'usagers')
    years : list[int], optional
        Années à charger. Par défaut: config.YEARS (exclut 2020).
    
    Returns
    -------
    pd.DataFrame
        Table fusionnée avec colonne 'annee' ajoutée.
    """
    if years is None:
        years = config.YEARS

    frames = []
    for year in years:
        filename = f"{table_name}-{year}.csv"
        filepath = os.path.join(config.DATA_DIR, filename)
        
        if not os.path.exists(filepath):
            print(f"  [WARN] Fichier manquant: {filename}")
            continue
        
        df = _read_csv_safe(filepath)
        
        # --- Harmonisation des colonnes ---
        # 2022 caractéristiques: Accident_Id -> Num_Acc
        if "Accident_Id" in df.columns:
            df.rename(columns={"Accident_Id": "Num_Acc"}, inplace=True)
        
        # Usagers 2019-2020 : pas de colonne id_usager
        if table_name == "usagers" and "id_usager" not in df.columns:
            df.insert(1, "id_usager", np.nan)
        
        df["annee"] = year
        frames.append(df)
        print(f"  [OK] {filename}: {len(df):,} lignes, {len(df.columns)} colonnes")
    
    if not frames:
        raise ValueError(f"Aucun fichier trouvé pour la table '{table_name}'")
    
    combined = pd.concat(frames, ignore_index=True)
    print(f"  => Total {table_name}: {len(combined):,} lignes\n")
    return combined


def load_all_tables(years: Optional[List[int]] = None) -> Dict[str, pd.DataFrame]:
    """
    Charge les 4 tables pour toutes les années configurées.
    
    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionnaire avec clés: 'caracteristiques', 'lieux', 'vehicules', 'usagers'
    """
    tables = {}
    for name in ["caracteristiques", "lieux", "vehicules", "usagers"]:
        print(f"Chargement de la table '{name}'...")
        tables[name] = load_table(name, years)
    return tables


def merge_all_tables(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Fusionne les 4 tables en un seul DataFrame via Num_Acc et num_veh.
    
    Stratégie de jointure :
    1. caracteristiques ← LEFT JOIN lieux  (sur Num_Acc)
    2. résultat ← LEFT JOIN vehicules     (sur Num_Acc, num_veh)
    3. résultat ← LEFT JOIN usagers       (sur Num_Acc, num_veh)
    
    Returns
    -------
    pd.DataFrame
        Table fusionnée complète.
    """
    caract = tables["caracteristiques"]
    lieux = tables["lieux"]
    vehicules = tables["vehicules"]
    usagers = tables["usagers"]
    
    # Éviter les doublons de colonnes (ex: 'annee' présent dans chaque table)
    lieux_cols = [c for c in lieux.columns if c not in caract.columns or c == "Num_Acc"]
    vehicules_cols = [c for c in vehicules.columns if c not in caract.columns or c in ["Num_Acc", "num_veh"]]
    usagers_cols = [c for c in usagers.columns if c not in vehicules.columns or c in ["Num_Acc", "num_veh"]]
    
    # Étape 1 : Lieux → Caractéristiques
    print("Fusion caractéristiques + lieux...")
    df = caract.merge(lieux[lieux_cols], on="Num_Acc", how="left")
    
    # Étape 2 : + Véhicules
    print("Fusion + véhicules...")
    df = df.merge(vehicules[vehicules_cols], on="Num_Acc", how="left")
    
    # Étape 3 : + Usagers (jointure sur Num_Acc ET num_veh)
    print("Fusion + usagers...")
    # Retirer colonnes doublons sauf les clés de jointure
    usagers_to_merge = usagers.drop(columns=["annee"], errors="ignore")
    merge_keys = ["Num_Acc", "num_veh"]
    usagers_cols_final = [c for c in usagers_to_merge.columns 
                          if c not in df.columns or c in merge_keys]
    df = df.merge(usagers_to_merge[usagers_cols_final], on=merge_keys, how="left")
    
    print(f"=> Table fusionnée finale : {len(df):,} lignes × {len(df.columns)} colonnes\n")
    return df
