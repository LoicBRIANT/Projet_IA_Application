import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, Optional, List

from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score,
    brier_score_loss, log_loss,
)
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

FIGURES_DIR = Path(__file__).parent.parent / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ─────────────────────────────────────────────
# 1. MÉTRIQUES COMPLÈTES
# ─────────────────────────────────────────────

def compute_metrics(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
    name: str = "Model",
) -> dict:
    """
    Calcule l'ensemble des métriques de performance pour un modèle.

    Métriques retournées :
    - ROC-AUC, Accuracy, F1, Precision, Recall
    - Average Precision (AP / PR-AUC)
    - Brier Score (calibration)
    - Log Loss
    """
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    metrics = {
        "Model": name,
        "ROC_AUC": round(roc_auc_score(y_test, proba), 4),
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "Avg_Precision": round(average_precision_score(y_test, proba), 4),
        "Brier_Score": round(brier_score_loss(y_test, proba), 4),
        "Log_Loss": round(log_loss(y_test, proba), 4),
    }
    return metrics


def evaluate_all_models(
    trained_models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Évalue tous les modèles sur le jeu de test et retourne un DataFrame comparatif.
    """
    print("Évaluation sur le jeu de test...")
    rows = []
    for name, model in trained_models.items():
        m = compute_metrics(model, X_test, y_test, threshold=threshold, name=name)
        rows.append(m)
        print(f"   {name:25s} ROC-AUC={m['ROC_AUC']:.4f}  F1={m['F1']:.4f}  "
              f"Acc={m['Accuracy']:.4f}  Brier={m['Brier_Score']:.4f}")

    df = pd.DataFrame(rows).set_index("Model")
    df_sorted = df.sort_values("ROC_AUC", ascending=False)
    print(f"Meilleur modèle : {df_sorted.index[0]}  (ROC-AUC = {df_sorted['ROC_AUC'].iloc[0]:.4f})")
    return df_sorted


def print_classification_reports(
    trained_models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
):
    """Affiche les rapports de classification détaillés."""
    print("Rapports de classification :")
    for name, model in trained_models.items():
        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= threshold).astype(int)
        print(f"\n{'='*50}\n  {name}\n{'='*50}")
        print(classification_report(y_test, y_pred, target_names=["No Rain", "Rain"]))


# ─────────────────────────────────────────────
# 2. COURBES ROC & PRÉCISION-RAPPEL
# ─────────────────────────────────────────────

def plot_roc_curves(
    trained_models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save: bool = True,
):
    """Trace les courbes ROC pour tous les modèles."""
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Aléatoire (AUC=0.50)")

    for i, (name, model) in enumerate(trained_models.items()):
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2.5,
                label=f"{name} (AUC = {auc:.4f})")

    ax.set_xlabel("Taux de Faux Positifs (FPR)", fontsize=12)
    ax.set_ylabel("Taux de Vrais Positifs (TPR)", fontsize=12)
    ax.set_title("Courbes ROC — Comparaison des modèles", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "09_roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_pr_curves(
    trained_models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save: bool = True,
):
    """Trace les courbes Précision-Rappel pour tous les modèles."""
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]

    baseline = y_test.mean()
    ax.axhline(y=baseline, color="k", linestyle="--", lw=1.5,
               label=f"Baseline (Précision={baseline:.2f})")

    for i, (name, model) in enumerate(trained_models.items()):
        proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        ax.plot(recall, precision, color=colors[i % len(colors)], lw=2.5,
                label=f"{name} (AP = {ap:.4f})")

    ax.set_xlabel("Rappel (Recall)", fontsize=12)
    ax.set_ylabel("Précision", fontsize=12)
    ax.set_title("Courbes Précision-Rappel — Comparaison des modèles",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "10_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(
    trained_models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
    save: bool = True,
):
    """Matrices de confusion pour tous les modèles."""
    n = len(trained_models)
    n_cols = min(n, 2)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows))
    if n == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    for idx, (name, model) in enumerate(trained_models.items()):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]

        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= threshold).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["No Rain", "Rain"],
                    yticklabels=["No Rain", "Rain"], ax=ax,
                    linewidths=1, linecolor="white")
        ax.set_title(f"{name}\n(Accuracy={accuracy_score(y_test, y_pred):.3f})",
                     fontweight="bold")
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")

        # Ajouter les pourcentages
        for i in range(2):
            for j in range(2):
                ax.text(j + 0.5, i + 0.75, f"({cm_pct[i, j]:.1%})",
                        ha="center", va="center", fontsize=9, color="gray")

    # Masquer les axes vides
    for idx in range(n, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    plt.suptitle("Matrices de confusion — Tous modèles",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "11_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────
# 3. IMPORTANCE DES VARIABLES
# ─────────────────────────────────────────────

def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    model_name: str = "Model",
    top_n: int = 20,
    save: bool = True,
):
    """
    Visualise l'importance des variables d'un modèle basé sur des arbres.
    Utilise les importances Gini/impureté natives du modèle.
    """
    if not hasattr(model, "feature_importances_"):
        print(f"     {model_name} n'a pas d'attribut feature_importances_")
        return

    importances = model.feature_importances_
    idx = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
    colors = plt.cm.RdYlGn(importances[idx] / importances[idx].max())
    ax.barh(np.array(feature_names)[idx], importances[idx], color=colors)
    ax.set_xlabel("Importance (Gini)", fontsize=12)
    ax.set_title(f"Top {top_n} variables importantes — {model_name}",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save:
        safe_name = model_name.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"14_feature_importance_{safe_name}.png",
                    dpi=150, bbox_inches="tight")
    plt.close()

    # Retourner un DataFrame
    df_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False)
    return df_imp


def plot_permutation_importance(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
    top_n: int = 20,
    n_repeats: int = 10,
    save: bool = True,
) -> pd.DataFrame:
    """
    Importance par permutation (model-agnostic, plus robuste que Gini).
    Mesure la dégradation du ROC-AUC quand une feature est mélangée.
    """
    print(f"Importance par permutation : {model_name}...")

    # Sur un sous-échantillon pour la rapidité
    n_sample = min(5000, len(X_test))
    idx = np.random.RandomState(RANDOM_STATE).choice(len(X_test), n_sample, replace=False)
    X_s = X_test.iloc[idx]
    y_s = y_test.iloc[idx]

    result = permutation_importance(
        model, X_s, y_s,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    perm_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance_Mean": result.importances_mean,
        "Importance_Std": result.importances_std,
    }).sort_values("Importance_Mean", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
    colors = ["#e74c3c" if v > 0 else "#95a5a6" for v in perm_df["Importance_Mean"]]
    ax.barh(perm_df["Feature"][::-1], perm_df["Importance_Mean"][::-1],
            xerr=perm_df["Importance_Std"][::-1],
            color=colors[::-1], capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Diminution du ROC-AUC (Permutation Importance)", fontsize=11)
    ax.set_title(f"Importance par Permutation — {model_name}",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save:
        safe_name = model_name.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"15_permutation_importance_{safe_name}.png",
                    dpi=150, bbox_inches="tight")
    plt.close()
    return perm_df


# ─────────────────────────────────────────────
# 4. PARTIAL DEPENDENCE PLOTS
# ─────────────────────────────────────────────

def plot_partial_dependence(
    model: Any,
    X_train: pd.DataFrame,
    features: List[str],
    model_name: str = "Model",
    save: bool = True,
):
    """
    Partial Dependence Plots (PDP) pour les features spécifiées.
    Montre l'effet marginal de chaque feature sur la prédiction.
    """
    print(f"Partial Dependence Plots : {model_name}...")

    valid_features = [f for f in features if f in X_train.columns]
    if not valid_features:
        print("     Aucune feature valide pour PDP")
        return

    n_sample = min(5000, len(X_train))
    idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train), n_sample, replace=False)
    X_s = X_train.iloc[idx]

    n_cols = min(3, len(valid_features))
    n_rows = (len(valid_features) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
    if len(valid_features) == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    display = PartialDependenceDisplay.from_estimator(
        model, X_s, valid_features,
        kind="average",
        ax=axes.flatten()[:len(valid_features)],
        grid_resolution=50,
        random_state=RANDOM_STATE,
    )

    for j in range(len(valid_features), n_rows * n_cols):
        axes.flatten()[j].set_visible(False)

    plt.suptitle(f"Partial Dependence Plots — {model_name}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        safe_name = model_name.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"16_pdp_{safe_name}.png",
                    dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────
# 5. ANALYSE DES ERREURS
# ─────────────────────────────────────────────

def analyze_errors(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df_raw: pd.DataFrame,
    threshold: float = 0.5,
    model_name: str = "BestModel",
    save: bool = True,
):
    """
    Analyse détaillée des erreurs :
    - Distribution des probabilités pour les VP, VN, FP, FN
    - Caractéristiques des faux positifs et faux négatifs
    """
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    # Catégories d'erreur
    error_type = pd.Series("TN", index=X_test.index)
    error_type[(y_test == 1) & (y_pred == 1)] = "TP"
    error_type[(y_test == 0) & (y_pred == 1)] = "FP"
    error_type[(y_test == 1) & (y_pred == 0)] = "FN"

    counts = error_type.value_counts()
    total = len(y_test)

    print(f"Analyse des erreurs — {model_name}")
    for cat, cnt in counts.items():
        print(f"   {cat}: {cnt:,} ({cnt/total*100:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Distribution des probabilités par catégorie
    colors = {"TP": "#2ecc71", "TN": "#3498db", "FP": "#e74c3c", "FN": "#f39c12"}
    for cat in ["TP", "TN", "FP", "FN"]:
        mask = error_type == cat
        if mask.any():
            axes[0].hist(proba[mask], bins=30, alpha=0.55,
                         label=f"{cat} (n={mask.sum():,})",
                         color=colors[cat], density=True)
    axes[0].axvline(x=threshold, color="black", linestyle="--", label=f"Seuil={threshold}")
    axes[0].set_xlabel("Probabilité prédite de pluie")
    axes[0].set_ylabel("Densité")
    axes[0].set_title("Distribution des probabilités par catégorie de prédiction",
                      fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Camembert des types d'erreur
    count_vals = [counts.get(c, 0) for c in ["TP", "TN", "FP", "FN"]]
    wedge_colors = [colors[c] for c in ["TP", "TN", "FP", "FN"]]
    labels_pie = [f"{c}\n{v:,}\n({v/total*100:.1f}%)"
                  for c, v in zip(["TP", "TN", "FP", "FN"], count_vals)]
    axes[1].pie(count_vals, labels=labels_pie, colors=wedge_colors,
                startangle=90, wedgeprops=dict(width=0.65),
                textprops={"fontsize": 10})
    axes[1].set_title(f"Répartition TP/TN/FP/FN — {model_name}", fontweight="bold")

    plt.suptitle("Analyse des erreurs de classification",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        safe_name = model_name.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"17_error_analysis_{safe_name}.png",
                    dpi=150, bbox_inches="tight")
    plt.close()

    return error_type


def plot_threshold_analysis(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "BestModel",
    save: bool = True,
):
    """
    Analyse de l'impact du seuil de décision sur Précision, Rappel et F1.
    Permet de choisir le seuil optimal selon le contexte métier.
    """
    proba = model.predict_proba(X_test)[:, 1]
    thresholds = np.linspace(0.1, 0.9, 81)

    precisions, recalls, f1s, accuracies = [], [], [], []
    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))
        f1s.append(f1_score(y_test, y_pred, zero_division=0))
        accuracies.append(accuracy_score(y_test, y_pred))

    best_f1_idx = np.argmax(f1s)
    best_threshold = thresholds[best_f1_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(thresholds, precisions, label="Précision", color="#3498db", lw=2)
    ax.plot(thresholds, recalls, label="Rappel", color="#e74c3c", lw=2)
    ax.plot(thresholds, f1s, label="F1-Score", color="#2ecc71", lw=2.5)
    ax.plot(thresholds, accuracies, label="Accuracy", color="#f39c12", lw=2, linestyle="--")
    ax.axvline(x=best_threshold, color="black", linestyle=":", lw=2,
               label=f"Seuil optimal F1 = {best_threshold:.2f}")
    ax.axvline(x=0.5, color="gray", linestyle="--", lw=1.5, alpha=0.7,
               label="Seuil standard = 0.50")
    ax.set_xlabel("Seuil de décision", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Impact du seuil de décision sur les métriques — {model_name}",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0.1, 0.9])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    if save:
        safe_name = model_name.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"18_threshold_analysis_{safe_name}.png",
                    dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Seuil optimal (F1 max) : {best_threshold:.2f}  (F1={f1s[best_f1_idx]:.4f})")
    return best_threshold


# ─────────────────────────────────────────────
# 6. TABLEAU RÉCAPITULATIF FINAL
# ─────────────────────────────────────────────

def plot_final_leaderboard(metrics_df: pd.DataFrame, save: bool = True):
    """Tableau HTML/visuel récapitulatif des performances finales."""
    fig, ax = plt.subplots(figsize=(14, max(3, len(metrics_df) + 2)))
    ax.axis("off")

    columns = ["ROC_AUC", "Accuracy", "F1", "Precision", "Recall",
               "Avg_Precision", "Brier_Score"]
    display_cols = [c for c in columns if c in metrics_df.columns]
    table_data = metrics_df[display_cols].reset_index()

    col_labels = ["Modèle"] + display_cols
    table = ax.table(
        cellText=table_data.values,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    # En-têtes en bleu marine
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2c3e50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Ligne du meilleur modèle en vert
    best_row = metrics_df["ROC_AUC"].idxmax()
    best_idx = list(metrics_df.index).index(best_row) + 1
    for j in range(len(col_labels)):
        table[best_idx, j].set_facecolor("#d5f5e3")

    # Lignes alternées
    for i in range(1, len(table_data) + 1):
        if i != best_idx:
            color = "#f9f9f9" if i % 2 == 0 else "white"
            for j in range(len(col_labels)):
                table[i, j].set_facecolor(color)

    plt.title("Tableau comparatif des modèles — Rain Prediction Challenge",
              fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "00_leaderboard.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Leaderboard sauvegardé.")
    return metrics_df
