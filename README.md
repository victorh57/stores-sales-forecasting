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
├── notebooks/        # Notebooks de la chaîne v4 (01, 04, 05, 06, 07, 11, 12)
│   └── archives/     # Études non retenues et anciennes soumissions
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

## Résultats

**Modèle final (v4) : RMSLE 0,3839 en validation, 0,3900 sur le classement public Kaggle.**
Synthèse complète (ce qui a marché, ce qui n'a pas marché, leçons) : [`reports/synthese.md`](reports/synthese.md).

Le fichier de la v4 se reproduit avec `notebooks/12_soumission_v4.ipynb` (≈ 20 min). Les notebooks 01, 04, 05, 06,
07 et 11 justifient ses choix ; les autres (études non retenues, anciennes soumissions) sont dans `notebooks/archives/`.

| Étape | Notebook | Validation (5 fenêtres) | Kaggle public |
|---|---|---|---|
| Exploration, modèles de référence | 01, 02, 04 | 0,437 (moyenne + jour de semaine) | |
| v1 : gradient boosting, retard 16 j | 03 | 0,3904 | 0,4312 |
| Étude des variables | 05 | promotions, identifiants, calendrier indispensables | |
| v2 : un modèle par groupe de jours de l'horizon | 06 | 0,3863 | 0,4227 |
| v3 : entraînement sans les jours de fermeture | 07, 09, 10 | 0,3853 | 0,3928 |
| Réglages des hyperparamètres (plateau) | 08 | ±0,001 | |
| **v4 : mélange de 4 modèles par horizon** | 11, 12 | **0,3839** | **0,3900** |
| v5 : pondération des lignes récentes (non retenue) | 13, 14 | 0,3823 | 0,3907 |
| Rentrée scolaire, diversité du mélange (non retenues) | 15, 16 | | 0,3915 (diagnostic) |
| v6 : historique long 2013-2015 (non retenue) | 17, 18 | 0,3796 | 0,3920 |

Validation : 5 fenêtres de 16 jours (4 quinzaines consécutives de juin à août 2017, et 16 → 31/08/2016),
entraînement sur les données antérieures à chaque fenêtre. Les jours de fermeture imprévisible (magasin qui
vendait le dernier jour connu et tombe à 0 sur toutes ses familles) sont exclus du score :
`src.evaluate.unforeseen_closures`, appliqué par `src.model.backtest`.
Règles appliquées aux prévisions (`src.model.apply_dead_rule`) : 0 pour les séries sans vente sur les
28 derniers jours connus, et pour les magasins fermés le dernier jour connu.
Les promotions non enregistrées (142 magasin-jours à 0 promotion ou presque, sans baisse des ventes, dont 5 dans le test)
sont détectées et remplacées dans `src/data.py` (tests : `python -m pytest`).
Le code partagé est dans `src/` : `data.py` (chargement, panel, correction des promotions, historique long), `features.py` (variables), `evaluate.py` (métrique, fenêtres de validation), `model.py` (entraînement, modèles par horizon, évaluation). Les expériences longues sont dans `experiments/` (le mélange v4 : `experiments/ensembles.py`).
