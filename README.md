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
2. Placer `kaggle.json` dans `~/.kaggle/` (ne jamais le versionner).
3. Accepter le règlement de la compétition sur Kaggle, puis télécharger les données :

```bash
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
unzip data/raw/store-sales-time-series-forecasting.zip -d data/raw
```
