# Store Sales — Time Series Forecasting

Projet de data science basé sur la compétition Kaggle
[Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

**Objectif :** prévoir les ventes journalières par magasin et par famille de produits
pour la chaîne de supermarchés équatorienne Favorita (horizon de 16 jours).
Métrique d'évaluation : RMSLE.

## Structure

```
├── data/
│   ├── raw/          # Données brutes téléchargées depuis Kaggle (non versionnées)
│   └── processed/    # Données nettoyées / transformées (non versionnées)
├── notebooks/        # Notebooks d'exploration et d'analyse
├── src/              # Code Python réutilisable (préparation, features, modèles)
├── experiments/      # Scripts d'expériences longues (résultats dans reports/results/)
├── models/           # Modèles entraînés (non versionnés)
├── reports/figures/  # Graphiques et résultats
└── requirements.txt
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Récupération des données

1. Créer un token API sur kaggle.com (Settings → API → Create New Token).
2. Enregistrer le jeton dans `~/.kaggle/access_token` (nouveaux jetons) ou placer `kaggle.json` dans `~/.kaggle/` (ancien format). Ne jamais le versionner.
3. Accepter le règlement de la compétition sur Kaggle, puis télécharger les données :

```bash
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
unzip data/raw/store-sales-time-series-forecasting.zip -d data/raw
```

## Avancement

| Étape | Notebook | Résultat |
|---|---|---|
| Analyse exploratoire | `notebooks/01_exploration.ipynb` | données faussées avant le 01/06/2015, cible en `log1p`, saisonnalités |
| Validation et modèles de référence | `notebooks/02_baselines.ipynb` | RMSLE validation : moyenne 0,524 → gradient boosting **0,404** |
| Première soumission Kaggle | `notebooks/03_submission.ipynb` | RMSLE Kaggle (public) : **0,431** |
| Validation sur 5 fenêtres de 16 jours | `notebooks/04_backtest.ipynb` | RMSLE moyenne (5 fenêtres) : référence 0,437 → gradient boosting **0,390** |
| Étude des variables | `notebooks/05_variables.ipynb` | aucune variable nuisible ; promotions, identifiants, calendrier indispensables ; nouveaux groupes sans effet |
| Modèles par horizon (4 groupes de jours) | `notebooks/06_horizon.ipynb` | RMSLE moyenne (5 fenêtres) : 0,390 → **0,386** ; Kaggle (public) : 0,431 → **0,423** |

Validation : 5 fenêtres de 16 jours (4 quinzaines consécutives de juin à août 2017, et 16 → 31/08/2016),
entraînement sur les données antérieures à chaque fenêtre. Les jours de fermeture imprévisible (magasin qui
vendait le dernier jour connu et tombe à 0 sur toutes ses familles) sont exclus du score :
`src.evaluate.unforeseen_closures`, appliqué par `src.model.backtest`.
Règles appliquées aux prévisions (`src.model.apply_dead_rule`) : 0 pour les séries sans vente sur les
28 derniers jours connus, et pour les magasins fermés le dernier jour connu.
Les promotions non enregistrées (142 magasin-jours à 0 promotion ou presque, sans baisse des ventes, dont 5 dans le test)
sont détectées et remplacées dans `src/data.py` (tests : `python -m pytest`).
Le code partagé est dans `src/` : `data.py` (chargement, panel, correction des promotions), `features.py` (variables), `evaluate.py` (métrique, dates).
