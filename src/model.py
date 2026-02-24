"""
model.py — Modèle Logit (Régression Logistique)
=================================================
Estimation, évaluation et interprétation du modèle de probabilité
d'accident grave pour les motocyclettes.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    brier_score_loss,
    log_loss,
)
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class LogitModel:
    """
    Classe encapsulant le modèle Logit pour la prédiction
    d'accidents graves de motocyclettes.
    """
    
    def __init__(self, test_size=None, random_state=None):
        self.test_size = test_size or config.TEST_SIZE
        self.random_state = random_state or config.RANDOM_STATE
        
        # Objets du modèle
        self.scaler = StandardScaler()
        self.sklearn_model = None
        self.statsmodels_result = None
        
        # Données
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        
        # Résultats
        self.results = {}
    
    def split_data(self, X: pd.DataFrame, y: pd.Series):
        """Division train/test stratifiée."""
        self.feature_names = X.columns.tolist()
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=self.test_size, 
            random_state=self.random_state,
            stratify=y,
        )
        
        print(f"Train: {len(self.X_train):,} ({self.y_train.mean():.1%} graves)")
        print(f"Test:  {len(self.X_test):,} ({self.y_test.mean():.1%} graves)")
    
    def scale_features(self):
        """Standardisation des features (centrage-réduction)."""
        X_train_scaled = self.scaler.fit_transform(self.X_train)
        X_test_scaled = self.scaler.transform(self.X_test)
        
        self.X_train_scaled = pd.DataFrame(
            X_train_scaled, columns=self.feature_names, index=self.X_train.index
        )
        self.X_test_scaled = pd.DataFrame(
            X_test_scaled, columns=self.feature_names, index=self.X_test.index
        )
    
    def fit_sklearn(self):
        """
        Estimation du modèle Logit avec scikit-learn.
        Régularisation L2 faible (C=10) pour la stabilité.
        """
        print("\n--- Estimation Logit (scikit-learn) ---")
        self.sklearn_model = LogisticRegression(
            penalty="l2",
            C=10,                    # Régularisation faible
            solver="lbfgs",
            max_iter=5000,
            random_state=self.random_state,
            class_weight="balanced",  # Gestion du déséquilibre des classes
            n_jobs=-1,
        )
        self.sklearn_model.fit(self.X_train_scaled, self.y_train)
        print("  Modèle sklearn estimé avec succès.")
    
    def fit_statsmodels(self):
        """
        Estimation du modèle Logit avec statsmodels.
        Fournit les p-values, intervalles de confiance, pseudo-R².
        """
        print("\n--- Estimation Logit (statsmodels) ---")
        # Ajouter constante
        X_train_const = sm.add_constant(self.X_train_scaled, has_constant="add")
        
        try:
            logit_model = sm.Logit(self.y_train, X_train_const)
            self.statsmodels_result = logit_model.fit(
                method="bfgs",
                maxiter=5000,
                disp=False,
            )
            print("  Modèle statsmodels estimé avec succès.")
            print(f"  Pseudo R² (McFadden): {self.statsmodels_result.prsquared:.4f}")
            print(f"  Log-Likelihood: {self.statsmodels_result.llf:.2f}")
            print(f"  AIC: {self.statsmodels_result.aic:.2f}")
            print(f"  BIC: {self.statsmodels_result.bic:.2f}")
        except Exception as e:
            print(f"  [WARN] Statsmodels échoué: {e}")
            print("  On continue avec sklearn uniquement.")
    
    def evaluate(self):
        """Évaluation complète du modèle sur le jeu de test."""
        print("\n" + "=" * 60)
        print("ÉVALUATION DU MODÈLE")
        print("=" * 60)
        
        # Prédictions
        y_pred = self.sklearn_model.predict(self.X_test_scaled)
        y_prob = self.sklearn_model.predict_proba(self.X_test_scaled)[:, 1]
        
        # Matrice de confusion
        cm = confusion_matrix(self.y_test, y_pred)
        
        # Métriques
        report = classification_report(self.y_test, y_pred, output_dict=True)
        roc_auc = roc_auc_score(self.y_test, y_prob)
        avg_precision = average_precision_score(self.y_test, y_prob)
        brier = brier_score_loss(self.y_test, y_prob)
        logloss = log_loss(self.y_test, y_prob)
        
        # Courbe ROC
        fpr, tpr, roc_thresholds = roc_curve(self.y_test, y_prob)
        
        # Courbe Precision-Recall
        precision_vals, recall_vals, pr_thresholds = precision_recall_curve(self.y_test, y_prob)
        
        # Stocker les résultats
        self.results = {
            "y_pred": y_pred,
            "y_prob": y_prob,
            "confusion_matrix": cm,
            "classification_report": report,
            "roc_auc": roc_auc,
            "avg_precision": avg_precision,
            "brier_score": brier,
            "log_loss": logloss,
            "fpr": fpr,
            "tpr": tpr,
            "roc_thresholds": roc_thresholds,
            "precision_curve": precision_vals,
            "recall_curve": recall_vals,
            "pr_thresholds": pr_thresholds,
        }
        
        # Affichage
        print(f"\nMatrice de confusion:")
        print(f"  {'':>20} Prédit Non-Grave  Prédit Grave")
        print(f"  {'Réel Non-Grave':>20}    {cm[0,0]:>8,}      {cm[0,1]:>8,}")
        print(f"  {'Réel Grave':>20}    {cm[1,0]:>8,}      {cm[1,1]:>8,}")
        
        print(f"\nMétriques de performance:")
        print(f"  Accuracy:           {report['accuracy']:.4f}")
        print(f"  Precision (grave):  {report['1']['precision']:.4f}")
        print(f"  Recall (grave):     {report['1']['recall']:.4f}")
        print(f"  F1-score (grave):   {report['1']['f1-score']:.4f}")
        print(f"  ROC AUC:            {roc_auc:.4f}")
        print(f"  Avg Precision (PR): {avg_precision:.4f}")
        print(f"  Brier Score:        {brier:.4f}")
        print(f"  Log Loss:           {logloss:.4f}")
        
        return self.results
    
    def cross_validate(self, k: int = 5):
        """Validation croisée stratifiée k-fold."""
        print(f"\n--- Validation croisée ({k}-fold) ---")
        
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.random_state)
        
        # On utilise toutes les données pour la CV
        X_all = pd.concat([self.X_train_scaled, self.X_test_scaled])
        y_all = pd.concat([self.y_train, self.y_test])
        
        scores_auc = cross_val_score(
            self.sklearn_model, X_all, y_all, 
            cv=cv, scoring="roc_auc", n_jobs=-1
        )
        scores_f1 = cross_val_score(
            self.sklearn_model, X_all, y_all, 
            cv=cv, scoring="f1", n_jobs=-1
        )
        
        self.results["cv_auc_scores"] = scores_auc
        self.results["cv_f1_scores"] = scores_f1
        
        print(f"  ROC AUC: {scores_auc.mean():.4f} ± {scores_auc.std():.4f}")
        print(f"  F1:      {scores_f1.mean():.4f} ± {scores_f1.std():.4f}")
        
        return scores_auc, scores_f1
    
    def get_odds_ratios(self, top_n: int = 25) -> pd.DataFrame:
        """
        Calcule les odds ratios et leurs intervalles de confiance.
        Utilise statsmodels si disponible, sinon sklearn.
        """
        print(f"\n--- Top {top_n} Odds Ratios ---")
        
        if self.statsmodels_result is not None:
            # Statsmodels: coefficients avec p-values et CI
            summary = self.statsmodels_result.summary2().tables[1]
            coef_df = pd.DataFrame({
                "feature": summary.index,
                "coef": summary["Coef."].values,
                "std_err": summary["Std.Err."].values,
                "z": summary["z"].values,
                "p_value": summary["P>|z|"].values,
                "ci_lower": summary["[0.025"].values,
                "ci_upper": summary["0.975]"].values,
            })
            # Retirer la constante
            coef_df = coef_df[coef_df["feature"] != "const"]
            coef_df["odds_ratio"] = np.exp(coef_df["coef"])
            coef_df["or_ci_lower"] = np.exp(coef_df["ci_lower"])
            coef_df["or_ci_upper"] = np.exp(coef_df["ci_upper"])
        else:
            # Sklearn: pas de p-values
            coefs = self.sklearn_model.coef_[0]
            coef_df = pd.DataFrame({
                "feature": self.feature_names,
                "coef": coefs,
                "odds_ratio": np.exp(coefs),
            })
        
        coef_df["abs_coef"] = coef_df["coef"].abs()
        coef_df = coef_df.sort_values("abs_coef", ascending=False)
        
        self.results["odds_ratios"] = coef_df
        
        return coef_df.head(top_n)
    
    def get_marginal_effects(self) -> pd.DataFrame:
        """
        Calcule les effets marginaux moyens (AME).
        Pour un Logit : AME = β * mean(p * (1-p))
        Utilise le calcul analytique direct (rapide) plutôt que statsmodels.get_margeff.
        """
        # Calcul analytique direct avec sklearn (rapide et fiable)
        y_prob_train = self.sklearn_model.predict_proba(self.X_train_scaled)[:, 1]
        avg_dphi = np.mean(y_prob_train * (1 - y_prob_train))
        coefs = self.sklearn_model.coef_[0]
        
        mfx_df = pd.DataFrame({
            "feature": self.feature_names,
            "marginal_effect": coefs * avg_dphi,
        })
        mfx_df["abs_effect"] = mfx_df["marginal_effect"].abs()
        mfx_df = mfx_df.sort_values("abs_effect", ascending=False)
        self.results["marginal_effects"] = mfx_df
        return mfx_df
    
    def save_results(self, output_dir: str = None):
        """Sauvegarde les résultats en CSV."""
        output_dir = output_dir or config.OUTPUTS_DIR
        os.makedirs(output_dir, exist_ok=True)
        
        # Odds ratios
        if "odds_ratios" in self.results:
            self.results["odds_ratios"].to_csv(
                os.path.join(output_dir, "odds_ratios.csv"), index=False, sep=";"
            )
        
        # Effets marginaux
        if "marginal_effects" in self.results:
            self.results["marginal_effects"].to_csv(
                os.path.join(output_dir, "marginal_effects.csv"), index=False, sep=";"
            )
        
        # Métriques
        metrics = {
            "roc_auc": self.results.get("roc_auc"),
            "avg_precision": self.results.get("avg_precision"),
            "brier_score": self.results.get("brier_score"),
            "log_loss": self.results.get("log_loss"),
            "accuracy": self.results.get("classification_report", {}).get("accuracy"),
        }
        if self.statsmodels_result is not None:
            metrics["pseudo_r2_mcfadden"] = self.statsmodels_result.prsquared
            metrics["aic"] = self.statsmodels_result.aic
            metrics["bic"] = self.statsmodels_result.bic
            metrics["log_likelihood"] = self.statsmodels_result.llf
        
        with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump({k: float(v) if v is not None else None for k, v in metrics.items()}, 
                      f, indent=2, ensure_ascii=False)
        
        # Statsmodels summary
        if self.statsmodels_result is not None:
            with open(os.path.join(output_dir, "statsmodels_summary.txt"), "w", encoding="utf-8") as f:
                f.write(str(self.statsmodels_result.summary2()))
        
        print(f"\nRésultats sauvegardés dans: {output_dir}")
    
    def run_full_pipeline(self, X: pd.DataFrame, y: pd.Series):
        """
        Pipeline complet d'estimation et évaluation.
        """
        print("\n" + "=" * 60)
        print("MODÈLE LOGIT — PIPELINE COMPLET")
        print("=" * 60)
        
        # 1. Split
        print("\n1. Division train/test...")
        self.split_data(X, y)
        
        # 2. Scaling
        print("\n2. Standardisation des features...")
        self.scale_features()
        
        # 3. Fit sklearn
        print("\n3. Estimation du modèle (sklearn)...")
        self.fit_sklearn()
        
        # 4. Fit statsmodels
        print("\n4. Estimation du modèle (statsmodels)...")
        self.fit_statsmodels()
        
        # 5. Evaluate
        print("\n5. Évaluation sur le jeu de test...")
        self.evaluate()
        
        # 6. Cross-validation
        print("\n6. Validation croisée...")
        self.cross_validate(k=5)
        
        # 7. Odds ratios
        print("\n7. Calcul des odds ratios...")
        self.get_odds_ratios(top_n=30)
        
        # 8. Marginal effects
        print("\n8. Calcul des effets marginaux...")
        self.get_marginal_effects()
        
        # 9. Save
        print("\n9. Sauvegarde des résultats...")
        self.save_results()
        
        return self.results
