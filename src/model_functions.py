import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from typing import Dict, Any, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, GridSearchCV, RandomizedSearchCV
)
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve

MODELS_DIR = Path(__file__).parent.parent / "models"
FIGURES_DIR = Path(__file__).parent.parent / "outputs" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ─────────────────────────────────────────────
# 1. DÉFINITION DES MODÈLES
# ─────────────────────────────────────────────

def get_baseline_models() -> Dict[str, Any]:
    """
    Retourne un dictionnaire de modèles avec leurs hyperparamètres par défaut.
    Tous les modèles produisent des probabilités (predict_proba).
    """
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=50,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=30,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
    }
    print(f"{len(models)} modèles initialisés : {list(models.keys())}")
    return models


# ─────────────────────────────────────────────
# 2. VALIDATION CROISÉE STRATIFIÉE
# ─────────────────────────────────────────────

def cross_validate_models(
    models: Dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    sample_size: Optional[int] = 30_000,
) -> pd.DataFrame:
    """
    Évalue chaque modèle par validation croisée stratifiée (n_splits folds).
    Un sous-échantillon peut être utilisé pour accélérer l'évaluation.

    Métriques : ROC-AUC, Accuracy, F1, Precision, Recall.

    Retourne un DataFrame récapitulatif.
    """
    print(f"Validation croisée ({n_splits} folds stratifiés)...")

    if sample_size and len(X) > sample_size:
        idx = np.random.RandomState(RANDOM_STATE).choice(len(X), sample_size, replace=False)
        X_cv = X.iloc[idx].reset_index(drop=True)
        y_cv = y.iloc[idx].reset_index(drop=True)
        print(f"   Sous-échantillon : {sample_size:,} observations")
    else:
        X_cv, y_cv = X, y

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["roc_auc", "accuracy", "f1", "precision", "recall"]

    results = []
    for name, model in models.items():
        print(f"   Évaluation : {name}...", end=" ", flush=True)
        scores = cross_validate(model, X_cv, y_cv, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"Model": name}
        for metric in scoring:
            key = f"test_{metric}"
            row[metric.replace("_", "-") + "_mean"] = scores[key].mean()
            row[metric.replace("_", "-") + "_std"] = scores[key].std()
        results.append(row)
        print(f"ROC-AUC={row['roc-auc_mean']:.4f} ± {row['roc-auc_std']:.4f}")

    df_results = pd.DataFrame(results).set_index("Model")
    return df_results


def plot_cv_comparison(cv_results: pd.DataFrame, save: bool = True):
    """Visualise la comparaison des modèles en validation croisée."""
    metrics = ["roc-auc_mean", "accuracy_mean", "f1_mean", "precision_mean", "recall_mean"]
    labels = ["ROC-AUC", "Accuracy", "F1", "Precision", "Recall"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- Bar chart multi-métriques ---
    x = np.arange(len(cv_results))
    width = 0.15
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6"]

    for i, (metric, label) in enumerate(zip(metrics, labels)):
        if metric in cv_results.columns:
            axes[0].bar(x + i * width, cv_results[metric], width,
                        label=label, color=colors[i], alpha=0.85)

    axes[0].set_xticks(x + width * 2)
    axes[0].set_xticklabels(cv_results.index, rotation=15, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Comparaison des modèles — Cross Validation", fontweight="bold")
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="y", alpha=0.3)

    # --- ROC-AUC avec barres d'erreur ---
    if "roc-auc_mean" in cv_results.columns and "roc-auc_std" in cv_results.columns:
        colors2 = ["#3498db", "#2ecc71", "#e67e22", "#e74c3c"]
        axes[1].barh(cv_results.index, cv_results["roc-auc_mean"],
                     xerr=cv_results["roc-auc_std"],
                     color=colors2[:len(cv_results)], alpha=0.85,
                     capsize=5)
        axes[1].set_xlim(0.5, 1.0)
        axes[1].set_xlabel("ROC-AUC")
        axes[1].set_title("ROC-AUC (moyenne ± écart-type CV)", fontweight="bold")
        axes[1].legend()
        axes[1].grid(axis="x", alpha=0.3)
        for i, (idx, row) in enumerate(cv_results.iterrows()):
            axes[1].text(row["roc-auc_mean"] + row["roc-auc_std"] + 0.002, i,
                         f"{row['roc-auc_mean']:.4f}", va="center", fontsize=10)

    plt.suptitle("Évaluation comparative des modèles (Cross-Validation)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "08_cv_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────
# 3. ENTRAÎNEMENT FINAL
# ─────────────────────────────────────────────

def train_all_models(
    models: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, Any]:
    """Entraîne tous les modèles sur le jeu d'entraînement complet."""
    trained = {}
    print("Entraînement des modèles sur le jeu d'entraînement...")
    for name, model in models.items():
        print(f"   Entraînement : {name}...", end=" ", flush=True)
        model.fit(X_train, y_train)
        trained[name] = model
    return trained


def save_models(trained_models: Dict[str, Any]):
    """Sauvegarde les modèles entraînés avec joblib."""
    for name, model in trained_models.items():
        path = MODELS_DIR / f"{name}.pkl"
        joblib.dump(model, path)
    print(f"{len(trained_models)} modèles sauvegardés dans {MODELS_DIR}/")


def load_model(name: str) -> Any:
    """Charge un modèle sauvegardé."""
    path = MODELS_DIR / f"{name}.pkl"
    return joblib.load(path)


# ─────────────────────────────────────────────
# 4. TUNING D'HYPERPARAMÈTRES
# ─────────────────────────────────────────────

def hyperparameter_tuning_rf(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str = "random",
    n_iter: int = 20,
    cv: int = 3,
    sample_size: int = 20_000,
) -> RandomForestClassifier:
    """
    Tuning de la Forêt Aléatoire par RandomizedSearchCV ou GridSearchCV.

    Paramètre `method` : 'random' (rapide) ou 'grid' (exhaustif).
    """
    print(f"Tuning Forêt Aléatoire (méthode={method})...")

    if len(X_train) > sample_size:
        idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train), sample_size, replace=False)
        X_s = X_train.iloc[idx]
        y_s = y_train.iloc[idx]
    else:
        X_s, y_s = X_train, y_train

    cv_strat = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)

    if method == "random":
        param_dist = {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [8, 10, 12, 15, None],
            "min_samples_split": [20, 30, 50, 100],
            "min_samples_leaf": [5, 10, 20],
            "max_features": ["sqrt", "log2", 0.5],
        }
        search = RandomizedSearchCV(
            RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv_strat,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=1,
        )
    else:
        param_grid = {
            "n_estimators": [200, 300],
            "max_depth": [10, 12, 15],
            "min_samples_split": [20, 50],
        }
        search = GridSearchCV(
            RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv_strat,
            n_jobs=-1,
            verbose=1,
        )

    search.fit(X_s, y_s)
    best = search.best_estimator_
    print(f"    Meilleurs paramètres RF : {search.best_params_}")
    print(f"    Meilleur ROC-AUC CV   : {search.best_score_:.4f}")
    return best


def hyperparameter_tuning_gb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 15,
    cv: int = 3,
    sample_size: int = 15_000,
) -> GradientBoostingClassifier:
    """
    Tuning du Gradient Boosting par RandomizedSearchCV.
    """
    print(f"Tuning Gradient Boosting (RandomizedSearch)...")

    if len(X_train) > sample_size:
        idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train), sample_size, replace=False)
        X_s = X_train.iloc[idx]
        y_s = y_train.iloc[idx]
    else:
        X_s, y_s = X_train, y_train

    cv_strat = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.05, 0.08, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "min_samples_split": [20, 50, 100],
    }

    search = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv_strat,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    search.fit(X_s, y_s)
    best = search.best_estimator_
    print(f"    Meilleurs paramètres GB : {search.best_params_}")
    print(f"    Meilleur ROC-AUC CV    : {search.best_score_:.4f}")
    return best


def plot_tuning_results(search_results: dict, save: bool = True):
    """
    Visualise l'évolution du score lors du tuning (si les résultats sont disponibles).
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, cv_scores in search_results.items():
        sorted_scores = sorted(cv_scores, reverse=True)
        ax.plot(range(1, len(sorted_scores) + 1), sorted_scores,
                marker="o", label=name, linewidth=2)
    ax.set_xlabel("Rang de la configuration (meilleur → pire)")
    ax.set_ylabel("ROC-AUC (CV)")
    ax.set_title("Évolution du score lors du tuning d'hyperparamètres", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "12_tuning_results.png", dpi=150, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────
# 5. CALIBRATION DES PROBABILITÉS
# ─────────────────────────────────────────────

def calibrate_model(
    model: Any,
    X_calib: pd.DataFrame,
    y_calib: pd.Series,
    method: str = "isotonic",
) -> CalibratedClassifierCV:
    """
    Calibre les probabilités d'un modèle déjà entraîné.
    Méthodes disponibles : 'sigmoid' (Platt) ou 'isotonic'.
    """
    print(f"Calibration des probabilités (méthode={method})...")
    calibrated = CalibratedClassifierCV(model, method=method)
    calibrated.fit(X_calib, y_calib)
    print("    Modèle calibré")
    return calibrated


def plot_calibration_curves(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save: bool = True,
):
    """
    Courbes de calibration (reliability diagram) pour tous les modèles.
    Permet de vérifier si les probabilités prédites sont bien calibrées.
    """

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]
    axes[0].plot([0, 1], [0, 1], "k--", label="Parfaitement calibré")

    for i, (name, model) in enumerate(models_dict.items()):
        prob_pos = model.predict_proba(X_test)[:, 1]
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_test, prob_pos, n_bins=10
        )
        axes[0].plot(mean_predicted_value, fraction_of_positives,
                     marker="o", label=name, color=colors[i % len(colors)], linewidth=2)
        axes[1].hist(prob_pos, bins=30, alpha=0.5,
                     label=name, color=colors[i % len(colors)])

    axes[0].set_xlabel("Probabilité prédite moyenne")
    axes[0].set_ylabel("Fraction de positifs réels")
    axes[0].set_title("Courbes de calibration", fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Probabilité prédite de pluie")
    axes[1].set_ylabel("Fréquence")
    axes[1].set_title("Distribution des probabilités prédites", fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    plt.suptitle("Calibration des probabilités — Tous modèles",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "13_calibration_curves.png", dpi=150, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────
# 6. SCÉNARIOS WHAT-IF
# ─────────────────────────────────────────────

def whatif_scenario(
    model: Any,
    X_ref: pd.DataFrame,
    feature: str,
    values: np.ndarray,
    prob_mean,
    n_samples: int = 500,
    save: bool = True,
    
):
    """
    Scénario what-if : fait varier une feature de `values[0]` à `values[-1]`
    et observe l'évolution de la probabilité de pluie prédite.
    """
    idx = np.random.RandomState(RANDOM_STATE).choice(len(X_ref), min(n_samples, len(X_ref)), replace=False)
    X_sample = X_ref.iloc[idx].copy()

    mean_probs = []
    for val in values:
        X_tmp = X_sample.copy()
        X_tmp[feature] = val
        probs = model.predict_proba(X_tmp)[:, 1]
        mean_probs.append(probs.mean())

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(values, mean_probs, marker="o", color="#e74c3c", linewidth=2.5)
    ax.fill_between(values, mean_probs, alpha=0.15, color="#e74c3c")
    ax.set_xlabel(f"Valeur de « {feature} »", fontsize=12)
    ax.set_ylabel("Probabilité moyenne de pluie demain", fontsize=12)
    ax.set_title(f"Scénario What-If : impact de « {feature} » sur P(pluie demain)",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.axhline(y=prob_mean, color='blue', linestyle='--', linewidth=1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    if save:
        safe = feature.replace("/", "_")
        fig.savefig(FIGURES_DIR / f"whatif_{safe}.png", dpi=150, bbox_inches="tight")
    plt.show()
    return dict(zip(values, mean_probs))
