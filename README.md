# Rain Prediction Challenge

**Laboratoire ETIS — IA et Applications**  
Proposé par **Souhila Arib**, Enseignante-chercheure en IA  
Réalisé dans le cadre du cours *IA et Applications*

---

## Contexte

Ce projet s'inscrit dans le cadre du **Rain Prediction Challenge**.  
L'objectif est de prédire la **probabilité qu'il pleuve le lendemain** à partir de données  
météorologiques journalières australiennes (dataset "Rain in Australia" — ~145 000 lignes, 23 variables).

---

## Structure du projet

```
rain_prediction_challenge/
│
├── data/
│   └── weatherAUS.csv          # Dataset principal (≈145 000 lignes, 23 colonnes)
│
├── src/
│   ├── data_functions.py       # EDA, nettoyage, feature engineering
│   ├── model_functions.py      # Construction, entraînement, tuning des modèles
│   └── evaluation_functions.py # Métriques, validation croisée, interprétabilité
│
├── outputs/
│   └── figures/                # Toutes les visualisations générées
│
├── models/                     # Modèles sauvegardés (.pkl)
│
├── Rain_Prediction_Challenge.ipynb  # Notebook Jupyter complet
├── requirements.txt            # Dépendances Python
└── README.md                   # Ce fichier
```

---

## Installation & Lancement

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-login>/rain-prediction-challenge.git
cd rain-prediction-challenge

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Utiliser le notebook Jupyter
jupyter notebook notebooks/Rain_Prediction_Challenge.ipynb
```

## Résultats principaux

| Modèle | ROC-AUC | Accuracy | F1-Score (Yes) |
|--------|---------|----------|----------------|
| Régression Logistique | ~0.86 | ~0.80 | ~0.63 |
| Arbre de Décision | ~0.85 | ~0.78 | ~0.62 |
| Forêt Aléatoire | ~0.88 | ~0.83 | ~0.65 |
| Gradient Boosting | ~0.87 | ~0.85 | ~0.59 |

> Meilleur modèle : **Gradient Boosting** après tuning d'hyperparamètres.


## Références

- Dataset Kaggle : [Weather Dataset Rattle Package](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
