"""
02_generate_figures.py — Génération de toutes les figures
==========================================================
Produit les visualisations pour le rapport :
  - Statistiques descriptives
  - Diagnostics du modèle Logit
  - Interprétation des résultats (odds ratios, effets marginaux)

Usage:
    python scripts/02_generate_figures.py
    (Exécuter APRÈS 01_run_pipeline.py)
"""

import os
import sys
import pickle
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Backend non-interactif
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
)
from sklearn.calibration import calibration_curve as sklearn_calibration_curve

# Ajout du répertoire racine
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
import config
from src.features import get_feature_labels_mapping

# =============================================================================
# CONFIGURATION VISUELLE
# =============================================================================
plt.rcParams.update({
    "figure.figsize": (12, 7),
    "figure.dpi": 150,
    "font.size": 11,
    "font.family": "sans-serif",
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
})

COLORS = {
    "primary": "#2563eb",
    "secondary": "#f59e0b",
    "danger": "#dc2626",
    "success": "#16a34a",
    "grave": "#dc2626",
    "non_grave": "#2563eb",
    "palette": ["#2563eb", "#dc2626", "#16a34a", "#f59e0b", "#8b5cf6", "#ec4899"],
}

FIG_DIR = config.FIGURES_DIR
os.makedirs(FIG_DIR, exist_ok=True)


def save_fig(fig, name: str):
    """Sauvegarde une figure en PNG et ferme."""
    path = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [OK] {name}.png")


# =============================================================================
# FIGURES DESCRIPTIVES
# =============================================================================

def fig_distribution_gravite(df):
    """Distribution de la gravité des accidents."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Gravité détaillée
    grav_counts = df["grav"].value_counts().sort_index()
    labels_grav = [config.LABELS_GRAV.get(int(k), str(k)) for k in grav_counts.index]
    colors_grav = ["#16a34a", "#dc2626", "#f59e0b", "#3b82f6"]
    axes[0].barh(labels_grav, grav_counts.values, color=colors_grav, edgecolor="white", height=0.6)
    axes[0].set_xlabel("Nombre d'usagers")
    axes[0].set_title("Gravité détaillée des blessures")
    for i, v in enumerate(grav_counts.values):
        axes[0].text(v + max(grav_counts.values)*0.01, i, f"{v:,}", va="center", fontweight="bold")
    
    # Variable binaire
    grave_counts = df["grave"].value_counts().sort_index()
    labels_bin = ["Non grave\n(indemne/léger)", "Grave\n(tué/hospitalisé)"]
    colors_bin = [COLORS["non_grave"], COLORS["grave"]]
    wedges, texts, autotexts = axes[1].pie(
        grave_counts.values, labels=labels_bin, colors=colors_bin,
        autopct="%1.1f%%", startangle=90, textprops={"fontsize": 12},
        explode=(0, 0.05),
    )
    autotexts[0].set_fontweight("bold")
    autotexts[1].set_fontweight("bold")
    axes[1].set_title("Variable cible binaire 'grave'")
    
    fig.suptitle("Distribution de la gravité — Accidents motocyclettes", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "01_distribution_gravite")


def fig_evolution_annuelle(df):
    """Évolution annuelle du nombre d'accidents et du taux de gravité."""
    yearly = df.groupby("annee").agg(
        n_accidents=("Num_Acc", "nunique"),
        n_usagers=("grave", "count"),
        n_graves=("grave", "sum"),
    )
    yearly["taux_grave"] = yearly["n_graves"] / yearly["n_usagers"] * 100
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    ax1.bar(yearly.index.astype(str), yearly["n_usagers"], color=COLORS["primary"], 
            alpha=0.7, label="Nb usagers moto")
    ax1.bar(yearly.index.astype(str), yearly["n_graves"], color=COLORS["danger"], 
            alpha=0.9, label="Dont graves")
    ax1.set_ylabel("Nombre d'usagers", color=COLORS["primary"])
    ax1.set_xlabel("Année")
    ax1.legend(loc="upper left")
    
    ax2 = ax1.twinx()
    ax2.plot(yearly.index.astype(str), yearly["taux_grave"], 
             color=COLORS["secondary"], marker="o", linewidth=2.5,
             markersize=10, label="Taux de gravité (%)")
    ax2.set_ylabel("Taux de gravité (%)", color=COLORS["secondary"])
    ax2.legend(loc="upper right")
    
    fig.suptitle("Évolution annuelle — Accidents motocyclettes (hors 2020)", 
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "02_evolution_annuelle")


def fig_type_moto(df):
    """Répartition et gravité par type de motocyclette."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    catv_counts = df.groupby("catv").agg(
        total=("grave", "count"),
        n_graves=("grave", "sum"),
    )
    catv_counts["taux_grave"] = catv_counts["n_graves"] / catv_counts["total"] * 100
    catv_counts["label"] = catv_counts.index.map(config.MOTO_CATEGORIES)
    catv_counts = catv_counts.sort_values("total", ascending=True)
    
    # Nb par type
    axes[0].barh(catv_counts["label"], catv_counts["total"], 
                 color=COLORS["primary"], edgecolor="white", height=0.6)
    axes[0].set_xlabel("Nombre d'usagers")
    axes[0].set_title("Répartition par type de motocyclette")
    for i, (_, row) in enumerate(catv_counts.iterrows()):
        axes[0].text(row["total"] + catv_counts["total"].max()*0.01, i, 
                     f"{int(row['total']):,}", va="center", fontsize=10)
    
    # Taux de gravité par type
    catv_sorted = catv_counts.sort_values("taux_grave", ascending=True)
    colors = [COLORS["danger"] if v > catv_counts["taux_grave"].mean() else COLORS["primary"] 
              for v in catv_sorted["taux_grave"]]
    axes[1].barh(catv_sorted["label"], catv_sorted["taux_grave"], 
                 color=colors, edgecolor="white", height=0.6)
    axes[1].axvline(catv_counts["taux_grave"].mean(), color="black", 
                    linestyle="--", linewidth=1, label=f"Moyenne: {catv_counts['taux_grave'].mean():.1f}%")
    axes[1].set_xlabel("Taux de gravité (%)")
    axes[1].set_title("Taux de gravité par type")
    axes[1].legend()
    
    fig.suptitle("Analyse par type de motocyclette", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "03_type_moto")


def fig_facteurs_risque(df):
    """Taux de gravité selon les principaux facteurs de risque."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    factors = [
        ("lum", config.LABELS_LUM, "Luminosité"),
        ("atm", config.LABELS_ATM, "Conditions atmosphériques"),
        ("agg", config.LABELS_AGG, "Localisation"),
        ("surf", config.LABELS_SURF, "État de surface"),
        ("prof", config.LABELS_PROF, "Profil en long"),
        ("col", config.LABELS_COL, "Type de collision"),
    ]
    
    for ax, (col, labels_dict, title) in zip(axes.flatten(), factors):
        if col not in df.columns:
            continue
        sub = df.dropna(subset=[col])
        grouped = sub.groupby(col).agg(
            total=("grave", "count"),
            n_graves=("grave", "sum"),
        )
        grouped["taux"] = grouped["n_graves"] / grouped["total"] * 100
        grouped = grouped[grouped["total"] >= 30]  # Min 30 obs
        grouped["label"] = grouped.index.map(lambda x: labels_dict.get(int(x), str(x)))
        grouped = grouped.sort_values("taux", ascending=True)
        
        mean_rate = sub["grave"].mean() * 100
        colors = [COLORS["danger"] if v > mean_rate else COLORS["primary"] for v in grouped["taux"]]
        
        ax.barh(grouped["label"], grouped["taux"], color=colors, edgecolor="white", height=0.6)
        ax.axvline(mean_rate, color="black", linestyle="--", linewidth=1, alpha=0.5)
        ax.set_xlabel("Taux de gravité (%)")
        ax.set_title(title, fontweight="bold")
    
    fig.suptitle("Taux de gravité selon les facteurs de risque", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "04_facteurs_risque")


def fig_age_sexe(df):
    """Gravité par tranche d'âge et sexe."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Par tranche d'âge
    if "tranche_age" in df.columns:
        age_data = df.dropna(subset=["tranche_age"])
        age_grouped = age_data.groupby("tranche_age", observed=True).agg(
            total=("grave", "count"),
            n_graves=("grave", "sum"),
        )
        age_grouped["taux"] = age_grouped["n_graves"] / age_grouped["total"] * 100
        
        ax = axes[0]
        x = range(len(age_grouped))
        ax.bar(x, age_grouped["total"] - age_grouped["n_graves"], 
               color=COLORS["non_grave"], label="Non grave", alpha=0.8)
        ax.bar(x, age_grouped["n_graves"], 
               bottom=age_grouped["total"] - age_grouped["n_graves"],
               color=COLORS["grave"], label="Grave", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(age_grouped.index, rotation=45)
        ax.set_ylabel("Nombre d'usagers")
        ax.set_title("Distribution par tranche d'âge")
        ax.legend()
        
        # Taux de gravité en ligne
        ax2 = ax.twinx()
        ax2.plot(x, age_grouped["taux"], color=COLORS["secondary"], 
                 marker="D", linewidth=2, markersize=8, label="Taux gravité (%)")
        ax2.set_ylabel("Taux de gravité (%)")
        ax2.legend(loc="upper left")
    
    # Par sexe
    if "sexe" in df.columns:
        sexe_data = df[df["sexe"].isin([1, 2])]
        sexe_grouped = sexe_data.groupby("sexe").agg(
            total=("grave", "count"),
            n_graves=("grave", "sum"),
        )
        sexe_grouped["taux"] = sexe_grouped["n_graves"] / sexe_grouped["total"] * 100
        sexe_grouped["label"] = sexe_grouped.index.map(config.LABELS_SEXE)
        
        ax = axes[1]
        bars = ax.bar(sexe_grouped["label"], sexe_grouped["taux"], 
                      color=[COLORS["primary"], COLORS["danger"]], 
                      edgecolor="white", width=0.5)
        ax.set_ylabel("Taux de gravité (%)")
        ax.set_title("Taux de gravité par sexe")
        for bar, val, total in zip(bars, sexe_grouped["taux"], sexe_grouped["total"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{val:.1f}%\n(n={total:,})", ha="center", fontweight="bold")
    
    fig.suptitle("Gravité selon l'âge et le sexe — Motocyclettes", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "05_age_sexe")


def fig_heure_periode(df):
    """Distribution horaire des accidents et taux de gravité."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    if "heure" in df.columns:
        hourly = df.groupby("heure").agg(
            total=("grave", "count"),
            n_graves=("grave", "sum"),
        )
        hourly["taux"] = hourly["n_graves"] / hourly["total"] * 100
        
        ax = axes[0]
        ax.fill_between(hourly.index, hourly["total"], alpha=0.3, color=COLORS["primary"])
        ax.plot(hourly.index, hourly["total"], color=COLORS["primary"], linewidth=2, label="Total")
        ax.fill_between(hourly.index, hourly["n_graves"], alpha=0.3, color=COLORS["danger"])
        ax.plot(hourly.index, hourly["n_graves"], color=COLORS["danger"], linewidth=2, label="Graves")
        ax.set_xlabel("Heure")
        ax.set_ylabel("Nombre d'accidents")
        ax.set_title("Distribution horaire des accidents")
        ax.set_xticks(range(0, 24))
        ax.legend()
        
        ax = axes[1]
        ax.bar(hourly.index, hourly["taux"], color=COLORS["secondary"], alpha=0.8, edgecolor="white")
        ax.axhline(df["grave"].mean() * 100, color="red", linestyle="--", 
                   linewidth=1.5, label=f"Moyenne: {df['grave'].mean()*100:.1f}%")
        ax.set_xlabel("Heure")
        ax.set_ylabel("Taux de gravité (%)")
        ax.set_title("Taux de gravité par heure")
        ax.set_xticks(range(0, 24))
        ax.legend()
    
    fig.suptitle("Analyse temporelle — Accidents motocyclettes", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "06_heure_periode")


def fig_vitesse_max(df):
    """Relation entre vitesse maximale autorisée et gravité."""
    if "vma" not in df.columns:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    vma_data = df[df["vma"].between(20, 130)].copy()
    
    # Distribution VMA par gravité
    ax = axes[0]
    ax.hist(vma_data[vma_data["grave"]==0]["vma"], bins=20, alpha=0.6, 
            color=COLORS["non_grave"], label="Non grave", density=True, edgecolor="white")
    ax.hist(vma_data[vma_data["grave"]==1]["vma"], bins=20, alpha=0.6, 
            color=COLORS["grave"], label="Grave", density=True, edgecolor="white")
    ax.set_xlabel("Vitesse maximale autorisée (km/h)")
    ax.set_ylabel("Densité")
    ax.set_title("Distribution VMA par gravité")
    ax.legend()
    
    # Taux de gravité par tranche VMA
    vma_bins = [0, 30, 50, 70, 90, 110, 131]
    vma_labels = ["≤30", "31-50", "51-70", "71-90", "91-110", "111-130"]
    vma_data["vma_bin"] = pd.cut(vma_data["vma"], bins=vma_bins, labels=vma_labels, right=True)
    
    vma_grouped = vma_data.groupby("vma_bin", observed=True).agg(
        total=("grave", "count"),
        n_graves=("grave", "sum"),
    )
    vma_grouped["taux"] = vma_grouped["n_graves"] / vma_grouped["total"] * 100
    
    ax = axes[1]
    bars = ax.bar(range(len(vma_grouped)), vma_grouped["taux"], 
                  color=COLORS["danger"], alpha=0.8, edgecolor="white")
    ax.set_xticks(range(len(vma_grouped)))
    ax.set_xticklabels(vma_grouped.index, rotation=45)
    ax.set_xlabel("Vitesse maximale autorisée (km/h)")
    ax.set_ylabel("Taux de gravité (%)")
    ax.set_title("Taux de gravité par tranche VMA")
    for bar, val, total in zip(bars, vma_grouped["taux"], vma_grouped["total"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{val:.1f}%\n(n={total:,})", ha="center", fontsize=9)
    
    fig.suptitle("Vitesse maximale autorisée et gravité", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "07_vitesse_max")


# =============================================================================
# FIGURES DU MODÈLE
# =============================================================================

def fig_confusion_matrix(model):
    """Matrice de confusion."""
    fig, ax = plt.subplots(figsize=(8, 7))
    cm = model.results["confusion_matrix"]
    
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=ax,
                xticklabels=["Non grave", "Grave"],
                yticklabels=["Non grave", "Grave"],
                annot_kws={"size": 16})
    ax.set_xlabel("Prédiction", fontsize=13)
    ax.set_ylabel("Réalité", fontsize=13)
    ax.set_title("Matrice de confusion — Modèle Logit", fontsize=15, fontweight="bold")
    
    fig.tight_layout()
    save_fig(fig, "08_confusion_matrix")


def fig_roc_curve(model):
    """Courbe ROC."""
    fig, ax = plt.subplots(figsize=(9, 8))
    
    fpr = model.results["fpr"]
    tpr = model.results["tpr"]
    auc = model.results["roc_auc"]
    
    ax.plot(fpr, tpr, color=COLORS["primary"], linewidth=2.5,
            label=f"Logit (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1,
            label="Aléatoire (AUC = 0.5)")
    ax.fill_between(fpr, tpr, alpha=0.1, color=COLORS["primary"])
    
    ax.set_xlabel("Taux de Faux Positifs (1 - Spécificité)")
    ax.set_ylabel("Taux de Vrais Positifs (Sensibilité)")
    ax.set_title("Courbe ROC — Modèle Logit", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=12)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.01])
    
    fig.tight_layout()
    save_fig(fig, "09_roc_curve")


def fig_precision_recall(model):
    """Courbe Precision-Recall."""
    fig, ax = plt.subplots(figsize=(9, 8))
    
    precision = model.results["precision_curve"]
    recall = model.results["recall_curve"]
    avg_prec = model.results["avg_precision"]
    
    ax.plot(recall, precision, color=COLORS["danger"], linewidth=2.5,
            label=f"Logit (AP = {avg_prec:.4f})")
    ax.fill_between(recall, precision, alpha=0.1, color=COLORS["danger"])
    
    # Ligne de base
    baseline = model.y_test.mean()
    ax.axhline(baseline, color="gray", linestyle="--", linewidth=1,
               label=f"Baseline (prévalence = {baseline:.3f})")
    
    ax.set_xlabel("Recall (Sensibilité)")
    ax.set_ylabel("Precision")
    ax.set_title("Courbe Precision-Recall — Modèle Logit", fontsize=15, fontweight="bold")
    ax.legend(loc="upper right", fontsize=12)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.01])
    
    fig.tight_layout()
    save_fig(fig, "10_precision_recall")


def fig_calibration(model):
    """Courbe de calibration (fiabilité)."""
    fig, ax = plt.subplots(figsize=(9, 8))
    
    y_prob = model.results["y_prob"]
    y_test = model.y_test
    
    prob_true, prob_pred = sklearn_calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")
    
    ax.plot(prob_pred, prob_true, marker="o", color=COLORS["primary"], 
            linewidth=2, markersize=8, label="Logit")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1,
            label="Calibration parfaite")
    
    brier = model.results["brier_score"]
    ax.set_xlabel("Probabilité prédite moyenne")
    ax.set_ylabel("Fréquence observée")
    ax.set_title(f"Courbe de calibration (Brier = {brier:.4f})", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    
    fig.tight_layout()
    save_fig(fig, "11_calibration")


def fig_distribution_probas(model):
    """Distribution des probabilités prédites."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    y_prob = model.results["y_prob"]
    y_test = model.y_test.values
    
    ax.hist(y_prob[y_test == 0], bins=50, alpha=0.6, color=COLORS["non_grave"], 
            label="Non grave", density=True, edgecolor="white")
    ax.hist(y_prob[y_test == 1], bins=50, alpha=0.6, color=COLORS["grave"], 
            label="Grave", density=True, edgecolor="white")
    
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Seuil = 0.5")
    ax.set_xlabel("Probabilité prédite P(grave=1)")
    ax.set_ylabel("Densité")
    ax.set_title("Distribution des probabilités prédites par classe", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    
    fig.tight_layout()
    save_fig(fig, "12_distribution_probas")


def fig_odds_ratios(model, top_n=20):
    """Top odds ratios (facteurs de risque et de protection)."""
    if "odds_ratios" not in model.results:
        return
    
    or_df = model.results["odds_ratios"].copy()
    label_map = get_feature_labels_mapping()
    or_df["label"] = or_df["feature"].map(label_map).fillna(or_df["feature"])
    
    # Top risque (OR > 1) et top protection (OR < 1)
    top_risk = or_df[or_df["odds_ratio"] > 1].nlargest(top_n, "odds_ratio")
    top_protect = or_df[or_df["odds_ratio"] < 1].nsmallest(top_n, "odds_ratio")
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Facteurs de risque
    ax = axes[0]
    top_risk_sorted = top_risk.sort_values("odds_ratio", ascending=True)
    ax.barh(top_risk_sorted["label"], top_risk_sorted["odds_ratio"], 
            color=COLORS["danger"], edgecolor="white", height=0.6, alpha=0.85)
    ax.axvline(1, color="black", linestyle="-", linewidth=1)
    ax.set_xlabel("Odds Ratio")
    ax.set_title(f"Top {top_n} facteurs de RISQUE (OR > 1)", fontweight="bold")
    for i, (_, row) in enumerate(top_risk_sorted.iterrows()):
        ax.text(row["odds_ratio"] + 0.02, i, f"{row['odds_ratio']:.2f}", 
                va="center", fontsize=9)
    
    # Facteurs de protection
    ax = axes[1]
    top_protect_sorted = top_protect.sort_values("odds_ratio", ascending=False)
    ax.barh(top_protect_sorted["label"], top_protect_sorted["odds_ratio"], 
            color=COLORS["success"], edgecolor="white", height=0.6, alpha=0.85)
    ax.axvline(1, color="black", linestyle="-", linewidth=1)
    ax.set_xlabel("Odds Ratio")
    ax.set_title(f"Top {top_n} facteurs de PROTECTION (OR < 1)", fontweight="bold")
    for i, (_, row) in enumerate(top_protect_sorted.iterrows()):
        ax.text(row["odds_ratio"] - 0.02, i, f"{row['odds_ratio']:.2f}", 
                va="center", ha="right", fontsize=9)
    
    fig.suptitle("Odds Ratios — Facteurs influençant la gravité des accidents moto",
                 fontsize=16, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "13_odds_ratios")


def fig_marginal_effects(model, top_n=20):
    """Top effets marginaux."""
    if "marginal_effects" not in model.results:
        return
    
    mfx_df = model.results["marginal_effects"].copy().head(top_n)
    label_map = get_feature_labels_mapping()
    mfx_df["label"] = mfx_df["feature"].map(label_map).fillna(mfx_df["feature"])
    
    fig, ax = plt.subplots(figsize=(14, 9))
    
    mfx_sorted = mfx_df.sort_values("marginal_effect", ascending=True)
    colors = [COLORS["danger"] if v > 0 else COLORS["success"] 
              for v in mfx_sorted["marginal_effect"]]
    
    ax.barh(mfx_sorted["label"], mfx_sorted["marginal_effect"] * 100, 
            color=colors, edgecolor="white", height=0.6, alpha=0.85)
    ax.axvline(0, color="black", linestyle="-", linewidth=1)
    ax.set_xlabel("Effet marginal moyen (points de pourcentage)")
    ax.set_title(f"Top {top_n} effets marginaux moyens — Modèle Logit", 
                 fontsize=15, fontweight="bold")
    
    for i, (_, row) in enumerate(mfx_sorted.iterrows()):
        val = row["marginal_effect"] * 100
        offset = 0.1 if val > 0 else -0.1
        ha = "left" if val > 0 else "right"
        ax.text(val + offset, i, f"{val:+.2f} pp", va="center", ha=ha, fontsize=9)
    
    fig.tight_layout()
    save_fig(fig, "14_effets_marginaux")


def fig_cv_scores(model):
    """Résultats de la validation croisée."""
    if "cv_auc_scores" not in model.results:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, scores, metric_name, color in [
        (axes[0], model.results["cv_auc_scores"], "ROC AUC", COLORS["primary"]),
        (axes[1], model.results["cv_f1_scores"], "F1-Score", COLORS["danger"]),
    ]:
        folds = range(1, len(scores) + 1)
        ax.bar(folds, scores, color=color, alpha=0.7, edgecolor="white")
        ax.axhline(scores.mean(), color="black", linestyle="--", linewidth=1.5,
                   label=f"Moyenne: {scores.mean():.4f}")
        ax.fill_between([0.5, len(scores)+0.5], 
                       scores.mean() - scores.std(), scores.mean() + scores.std(),
                       alpha=0.1, color=color)
        ax.set_xlabel("Fold")
        ax.set_ylabel(metric_name)
        ax.set_title(f"Validation croisée — {metric_name}", fontweight="bold")
        ax.set_xticks(folds)
        ax.legend()
        for i, v in enumerate(scores):
            ax.text(i+1, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
    
    fig.suptitle("Validation croisée 5-fold — Stabilité du modèle", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "15_validation_croisee")


def fig_correlation_features(X):
    """Matrice de corrélation des variables numériques."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    # Sélectionner max 20 features les plus importantes
    if len(numeric_cols) > 25:
        variances = X[numeric_cols].var().sort_values(ascending=False)
        numeric_cols = variances.head(25).index
    
    fig, ax = plt.subplots(figsize=(14, 12))
    corr = X[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, ax=ax,
                square=True, linewidths=0.5, annot=False,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Matrice de corrélation (top 25 features par variance)", 
                 fontsize=14, fontweight="bold")
    
    fig.tight_layout()
    save_fig(fig, "16_correlation_matrix")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("GÉNÉRATION DES FIGURES")
    print("=" * 60)
    
    # Charger les données sauvegardées
    data_path = os.path.join(config.OUTPUTS_DIR, "df_clean_for_figures.pkl")
    model_path = os.path.join(config.OUTPUTS_DIR, "model_full.pkl")
    
    if not os.path.exists(data_path) or not os.path.exists(model_path):
        print("[ERREUR] Exécutez d'abord 01_run_pipeline.py !")
        sys.exit(1)
    
    print("Chargement du dataset...")
    with open(data_path, "rb") as f:
        df = pickle.load(f)
    
    print("Chargement du modèle...")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    
    print(f"\nDataset: {len(df):,} lignes")
    print(f"Figures seront sauvegardées dans: {FIG_DIR}\n")
    
    # --- Figures descriptives ---
    print("--- Figures descriptives ---")
    fig_distribution_gravite(df)
    fig_evolution_annuelle(df)
    fig_type_moto(df)
    fig_facteurs_risque(df)
    fig_age_sexe(df)
    fig_heure_periode(df)
    fig_vitesse_max(df)
    
    # --- Figures du modèle ---
    print("\n--- Figures du modèle ---")
    fig_confusion_matrix(model)
    fig_roc_curve(model)
    fig_precision_recall(model)
    fig_calibration(model)
    fig_distribution_probas(model)
    fig_odds_ratios(model, top_n=20)
    fig_marginal_effects(model, top_n=20)
    fig_cv_scores(model)
    
    # Corrélation (besoin de reconstruire X)
    print("\n--- Figure de corrélation ---")
    from src.features import build_feature_matrix
    import io
    from contextlib import redirect_stdout
    with redirect_stdout(io.StringIO()):
        X, y, _ = build_feature_matrix(df)
    fig_correlation_features(X)
    
    print(f"\n{'='*60}")
    print(f"  {len(os.listdir(FIG_DIR))} figures générées dans {FIG_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
