import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ─────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────
NUMERIC_COLS = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm",
]

CATEGORICAL_COLS = [
    "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday",
]

WIND_DIRS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]

FIGURES_DIR = Path(__file__).parent.parent / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. APERÇU DU DATASET
# ─────────────────────────────────────────────


def basic_info(df: pd.DataFrame) -> dict:
    """Retourne un dictionnaire avec les informations de base du dataset."""
    info = {
        "shape": df.shape,
        "missing_total": df.isnull().sum().sum(),
        "missing_pct": (df.isnull().sum().sum() / len(df) * 100).round(2),
        "target_distribution": df["RainTomorrow"].value_counts(normalize=True).round(3).to_dict(),
        "date_range": (df["Date"].min(), df["Date"].max()) if "Date" in df.columns else None,
        "n_locations": df["Location"].nunique() if "Location" in df.columns else None,
    }
    print("Informations générales :")
    print(f"   Dimensions          : {info['shape']}")
    print(f"   Valeurs manquantes  : {info['missing_total']:,} ({info['missing_pct']}%)")
    print(f"   Cible (RainTomorrow): {info['target_distribution']}")
    print(f"   Période             : de {info['date_range'][0].date()} au {info['date_range'][1].date()}")
    print(f"   Nombre de location  : {info['n_locations']}")
    return info


# ─────────────────────────────────────────────
# 2. ANALYSE EXPLORATOIRE (EDA)
# ─────────────────────────────────────────────

def plot_missing_values(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Visualise les valeurs manquantes par colonne."""
    missing = (
        df.isnull().sum()
        .reset_index()
        .rename(columns={"index": "Feature", 0: "Missing"})
    )
    missing["Pct"] = (missing["Missing"] / len(df) * 100).round(2)
    missing = missing[missing["Missing"] > 0].sort_values("Pct", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#e74c3c" if p > 30 else "#f39c12" if p > 10 else "#3498db" for p in missing["Pct"]]
    bars = ax.barh(missing["Feature"], missing["Pct"], color=colors)
    
    ax.set_xlabel("Pourcentage de valeurs manquantes (%)", fontsize=12)
    ax.set_title("Valeurs manquantes par variable", fontsize=14, fontweight="bold")

    #ligne seuil
    ax.axvline(x=30, color="red", linestyle="--", alpha=0.6, label="Seuil 30%")
    ax.axvline(x=10, color="orange", linestyle="--", alpha=0.6, label="Seuil 10%")

    # % à côté des barres
    for bar, pct in zip(bars, missing["Pct"]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{pct:.1f}%", va="center", fontsize=9)

    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "01_missing_values.png", dpi=150, bbox_inches="tight")
    plt.show()
    return missing


def plot_target_distribution(df: pd.DataFrame, save: bool = True):
    """Visualise la distribution de la variable cible."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    counts = df["RainTomorrow"].value_counts()
    colors = ["#3498db", "#e74c3c"]
    axes[0].bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    for i, (label, val) in enumerate(counts.items()):
        axes[0].text(i, val + 500, f"{val:,}\n({val/len(df)*100:.1f}%)",
                     ha="center", fontsize=11, fontweight="bold")
    axes[0].set_title("Distribution de RainTomorrow", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Nombre d'observations")
    axes[0].set_ylim(0, counts.max() * 1.15)

    axes[1].pie(counts.values, labels=counts.index, colors=colors,
                autopct="%1.1f%%", startangle=90,
                wedgeprops=dict(width=0.6), textprops={"fontsize": 12})
    axes[1].set_title("Proportion pluie / pas de pluie", fontsize=13, fontweight="bold")

    plt.suptitle("Variable cible : RainTomorrow", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "02_target_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_numeric_distributions(df: pd.DataFrame, save: bool = True):
    """Distributions des variables numériques, séparées par cible."""
    cols = [c for c in NUMERIC_COLS if c in df.columns]
    n_cols = 4
    n_rows = (len(cols) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        ax = axes[i]
        for label, color in [("No", "#3498db"), ("Yes", "#e74c3c")]:
            subset = df[df["RainTomorrow"] == label][col].dropna()
            ax.hist(subset, bins=40, alpha=0.55, color=color, label=label, density=True)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.legend(title="RainTomorrow", fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Distributions des variables numériques par RainTomorrow",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "03_numeric_distributions.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame, save: bool = True):
    """Heatmap des corrélations entre variables numériques."""
    numeric_df = df[NUMERIC_COLS].select_dtypes(include=np.number).copy()

    # Encode RainTomorrow and RainToday as binary (0 for 'No', 1 for 'Yes')
    for col in ['RainTomorrow', 'RainToday']:
        if col in df.columns:
            numeric_df[col] = df[col].map({'No': 0, 'Yes': 1})

    corr = numeric_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0,
                annot=True, fmt=".2f", annot_kws={"size": 8},
                square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Matrice de corrélation",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "04_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.show()
    return corr


def plot_rain_by_location(df: pd.DataFrame, top_n: int = 20, save: bool = True):
    """Taux de pluie par localité (top N)."""
    rain_loc = (
        df.groupby("Location")["RainTomorrow"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(rain_loc.index, rain_loc.values,
                  color=plt.cm.RdYlGn_r(rain_loc.values / rain_loc.max()),
                  edgecolor="white")
    ax.set_xlabel("Localité", fontsize=12)
    ax.set_ylabel("Taux de pluie (%)", fontsize=12)
    ax.set_title(f"Top {top_n} localités — Taux de pluie le lendemain",
                 fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.axhline(y=df["RainTomorrow"].eq("Yes").mean() * 100,
               color="navy", linestyle="--", label="Moyenne globale")
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "05_rain_by_location.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_seasonal_analysis(df: pd.DataFrame, save: bool = True):
    """Analyse saisonnière du taux de pluie."""
    df2 = df.copy()
    df2["Month"] = df2["Date"].dt.month
    df2["Season"] = df2["Month"].map({
        12: "Été", 1: "Été", 2: "Été",
        3: "Automne", 4: "Automne", 5: "Automne",
        6: "Hiver", 7: "Hiver", 8: "Hiver",
        9: "Printemps", 10: "Printemps", 11: "Printemps",
    })

    monthly = (
        df2.groupby("Month")["RainTomorrow"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    month_names = ["Jan", "Fév", "Mar", "Avr", "Mai", "Jun", "Jul", "Aoû", "Sep", "Oct", "Nov", "Déc"]
    axes[0].plot(monthly["Month"], monthly["RainTomorrow"],
                 marker="o", color="#2980b9", linewidth=2.5, markersize=8)
    axes[0].fill_between(monthly["Month"], monthly["RainTomorrow"], alpha=0.2, color="#2980b9")
    axes[0].set_xticks(range(1, 13))
    axes[0].set_xticklabels(month_names)
    axes[0].set_ylabel("Taux de pluie (%)")
    axes[0].set_title("Taux de pluie mensuel", fontweight="bold")
    axes[0].grid(alpha=0.3)

    season_order = ["Été", "Automne", "Hiver", "Printemps"]
    season_rain = (
        df2.groupby("Season")["RainTomorrow"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reindex(season_order)
    )
    season_colors = ["#f39c12", "#e67e22", "#3498db", "#2ecc71"]
    axes[1].bar(season_rain.index, season_rain.values, color=season_colors, edgecolor="white")
    for i, (s, v) in enumerate(season_rain.items()):
        axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontweight="bold")
    axes[1].set_ylabel("Taux de pluie (%)")
    axes[1].set_title("Taux de pluie par saison (Australie)", fontweight="bold")

    plt.suptitle("Analyse saisonnière des précipitations", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "06_seasonal_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────
# 3. NETTOYAGE & IMPUTATION
# ─────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Stratégie d'imputation :
    - On enlève les colonnes 'Sunshine', 'Evaporation', 'Cloud3pm', 'Cloud9am' parce qu'il manque trop de valeur
    - On enlève les lignes où les valeurs sont nulles dans les colonnes'Pressure9am', 'Pressure3pm','WindDir9am','WindGustDir', 'WindGustSpeed', 'RainTomorrow', 'WindDir3pm', 'RainToday'
    - Variables numériques  → médiane par localité (sinon médiane globale)
    '''
    df = df.copy()

    print("Imputation des valeurs manquantes...")

    df = df.drop(['Sunshine', 'Evaporation', 'Cloud3pm', 'Cloud9am'], axis=1)

    df = df.dropna(subset=['RainTomorrow'])
    df = df.dropna(subset=['WindDir3pm'])
    df = df.dropna(subset=['RainToday'])
    df = df.dropna(subset=['Pressure9am'])
    df = df.dropna(subset=['Pressure3pm'])
    df = df.dropna(subset=['WindDir9am'])
    df = df.dropna(subset=['WindGustDir'])
    df = df.dropna(subset=['WindGustSpeed'])

    # Numériques : médiane par Location
    for col in NUMERIC_COLS:
        if col not in df.columns:
            continue
        df[col] = df.groupby("Location")[col].transform(
            lambda x: x.fillna(x.median())
        )
        # Résidus globaux
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    remaining = df.isnull().sum().sum()
    print(f"   Valeurs manquantes restantes : {remaining}")
    return df


# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def encode_wind_direction(direction: pd.Series) -> pd.DataFrame:
    """
    Encode la direction du vent en composantes sin/cos circulaires
    pour préserver la continuité angulaire (N ↔ NNE ↔ ... ↔ NNW ↔ N).
    """
    angle_map = {d: i * (360 / len(WIND_DIRS)) for i, d in enumerate(WIND_DIRS)}
    angles = direction.map(angle_map).fillna(0)
    rad = np.deg2rad(angles)
    return pd.DataFrame({
        f"{direction.name}_sin": np.sin(rad),
        f"{direction.name}_cos": np.cos(rad),
    })


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée de nouvelles variables météorologiques à partir des variables brutes.

    Nouvelles features :
    - TempRange         : amplitude thermique journalière
    - TempMean          : température moyenne journalière
    - HumidityDiff      : variation d'humidité 9h→15h
    - PressureDiff      : variation de pression 9h→15h
    - PressureMean      : pression moyenne
    - WindSpeedMean     : vitesse vent moyenne
    - RainTodayBinary   : RainToday encodé en 0/1
    - Month, DayOfYear  : variables temporelles
    - Season            : saison (0=Été, 1=Automne, 2=Hiver, 3=Printemps)
    - IsWeekend         : indicateur week-end
    - TempHumidity_3pm  : interaction température × humidité à 15h
    - WindGustDir_sin/cos, WindDir9am_sin/cos, WindDir3pm_sin/cos
    """
    df = df.copy()

    # Amplitude et moyenne thermique
    df["TempRange"] = df["MaxTemp"] - df["MinTemp"]
    df["TempMean"] = (df["MaxTemp"] + df["MinTemp"]) / 2

    # Différences temporelles
    df["HumidityDiff"] = df["Humidity3pm"] - df["Humidity9am"]
    df["WindSpeedMean"] = (df["WindSpeed9am"] + df["WindSpeed3pm"]) / 2

    # Interaction température × humidité (Heat Index proxy)
    df["TempHumidity_3pm"] = df["Temp3pm"] * df["Humidity3pm"] / 100

    # Encodage binaire de RainToday
    df["RainTodayBinary"] = (df["RainToday"] == "Yes").astype(int)

    # Variables temporelles
    if "Date" in df.columns:
        df["Month"] = df["Date"].dt.month
        df["DayOfYear"] = df["Date"].dt.dayofyear
        df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
        df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
        df["Season"] = df["Month"].map({
            12: 0, 1: 0, 2: 0,     # Été
            3: 1, 4: 1, 5: 1,       # Automne
            6: 2, 7: 2, 8: 2,       # Hiver
            9: 3, 10: 3, 11: 3,     # Printemps
        })

    # Encodage circulaire des directions de vent
    for col in ["WindGustDir", "WindDir9am", "WindDir3pm"]:
        if col in df.columns:
            enc = encode_wind_direction(df[col])
            df = pd.concat([df, enc], axis=1)
            df.drop(columns=[col], inplace=True)

    # Encodage de RainToday et suppression des colonnes brutes inutiles
    df.drop(columns=["RainToday", "Location", "Date"], errors="ignore", inplace=True)

    print(f"   Dimensions après feature engineering : {df.shape}")
    new_features = [
        "TempRange", "TempMean", "HumidityDiff", 
        "WindSpeedMean", "TempHumidity_3pm",
        "RainTodayBinary", "Month_sin", "Month_cos", "Season",
    ]
    print(f"   Nouvelles features : {[f for f in new_features if f in df.columns]}")
    return df


def encode_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare X et y, encode la cible en 0/1."""
    y = (df["RainTomorrow"] == "Yes").astype(int)
    X = df.drop(columns=["RainTomorrow"])
    print(f"Cible encodée : {y.value_counts().to_dict()}")
    return X, y


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame
                   ) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Standardise les features numériques (µ=0, σ=1)."""
    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_sc = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    return X_train_sc, X_test_sc, scaler


def plot_feature_correlations_with_target(X: pd.DataFrame, y: pd.Series, save: bool = True):
    """Corrélation de chaque feature avec la cible."""
    Xy = X.copy()
    Xy["RainTomorrow"] = y
    corr = Xy.corr()["RainTomorrow"].drop("RainTomorrow").sort_values()

    fig, ax = plt.subplots(figsize=(10, max(8, len(corr) * 0.3)))
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Corrélation de Pearson avec RainTomorrow")
    ax.set_title("Corrélation des features avec la variable cible",
                 fontweight="bold", fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "07_feature_target_correlation.png", dpi=150, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────
# 5. PIPELINE COMPLET
# ─────────────────────────────────────────────

def full_preprocessing_pipeline(filepath: str
                                  ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Pipeline complet :
    1. Chargement
    2. EDA basique
    3. Gestion des manquants
    4. Feature engineering
    5. Encodage cible
    Retourne (X, y, df_raw).
    """
    df_raw = load_data(filepath)
    basic_info(df_raw)

    # EDA
    plot_missing_values(df_raw)
    plot_target_distribution(df_raw)
    plot_numeric_distributions(df_raw)
    plot_correlation_heatmap(df_raw)
    plot_rain_by_location(df_raw)
    plot_seasonal_analysis(df_raw)
    print("Figures EDA sauvegardées dans outputs/figures/")

    # Nettoyage
    df_clean = handle_missing_values(df_raw)

    # Feature engineering
    df_feat = feature_engineering(df_clean)

    # Séparation X / y
    X, y = encode_target(df_feat)

    # Corrélation features–cible
    plot_feature_correlations_with_target(X, y)

    print(f"Preprocessing terminé, X: {X.shape}, y: {y.shape}")
    return X, y, df_raw
