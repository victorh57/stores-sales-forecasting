"""Chargement des données brutes et construction du panel complet (date × magasin × famille)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'

# Avant cette date, plusieurs familles ont des mois entiers de ventes non enregistrées
# (faux zéros, cf. notebooks/01_exploration.ipynb) : on ne s'en sert pas.
CLEAN_START = pd.Timestamp('2015-06-01')


def load_raw(data_dir=RAW):
    """Charge les 6 fichiers de la compétition, dates parsées."""
    d = Path(data_dir)
    read = lambda name, **kw: pd.read_csv(d / f'{name}.csv', **kw)
    return {
        'train': read('train', parse_dates=['date']),
        'test': read('test', parse_dates=['date']),
        'stores': read('stores'),
        'transactions': read('transactions', parse_dates=['date']),
        'oil': read('oil', parse_dates=['date']),
        'holidays': read('holidays_events', parse_dates=['date']),
    }


def build_panel(train, test, start=CLEAN_START):
    """Grille complète date × magasin × famille, de `start` à la fin du test.

    Colonnes : date, store_nbr, family, sales (NaN sur le test et les jours fermés),
    onpromotion, closed (25 décembre, absent des données), is_test, id.
    """
    full = pd.concat([train, test], ignore_index=True)
    full = full[full.date >= start]
    dates = pd.date_range(start, full.date.max(), freq='D')
    keys = full[['store_nbr', 'family']].drop_duplicates().sort_values(['store_nbr', 'family'])
    grid = pd.MultiIndex.from_product(
        [dates, keys.store_nbr.unique(), np.sort(keys.family.unique())],
        names=['date', 'store_nbr', 'family'],
    ).to_frame(index=False)
    panel = grid.merge(full, on=['date', 'store_nbr', 'family'], how='left')
    panel['closed'] = (panel.date.dt.month == 12) & (panel.date.dt.day == 25)
    panel['is_test'] = panel.date > train.date.max()
    panel['onpromotion'] = panel.onpromotion.fillna(0)
    # sales reste NaN les 25/12 : jour sans information, ignoré dans les moyennes glissantes
    return panel.sort_values(['date', 'store_nbr', 'family'], ignore_index=True)
