# Projet Data Science — Kaggle

Projet de data science basé sur un jeu de données Kaggle (à définir).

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
3. Télécharger le jeu de données :

```bash
kaggle datasets download -d <owner>/<dataset> -p data/raw --unzip
```
