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


def build_panel(train, test, start=CLEAN_START, fix_promo=True):
    """Grille complète date × magasin × famille, de `start` à la fin du test.

    Colonnes : date, store_nbr, family, sales (NaN sur le test et les jours fermés),
    onpromotion, closed (25 décembre, absent des données), is_test, id, et `promo_gap`
    si `fix_promo` (promotions non enregistrées, corrigées par `fix_promo_gaps`).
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
    panel = panel.sort_values(['date', 'store_nbr', 'family'], ignore_index=True)
    return fix_promo_gaps(panel) if fix_promo else panel


def promo_gap_days(panel, window=15, min_ref=20, max_ratio=0.05, min_sales_ratio=0.2):
    """Magasin-jours où les promotions n'ont pas été enregistrées.

    Signature observée dans les données : *toutes* les familles du magasin passent à 0 promotion
    (ou presque : le 17/08/2017, 1 promotion contre 500 la veille) le même jour, alors que le
    magasin en a d'habitude (médiane glissante ≥ `min_ref`), et sans baisse des ventes.
    Un magasin-jour est retenu si ses promotions totales sont ≤ `max_ratio` × la médiane glissante.
    On exclut les 1er janvier et les jours de fermeture (ventes du magasin < `min_sales_ratio`
    × niveau habituel), où l'absence de promotion est réelle.
    Renvoie une matrice booléenne dates × magasins.
    """
    roll_med = lambda w: w.rolling(window, center=True, min_periods=5).median()
    promo = panel.pivot_table(index='date', columns='store_nbr', values='onpromotion', aggfunc='sum')
    sales = panel.pivot_table(index='date', columns='store_nbr', values='sales', aggfunc='sum', dropna=False)
    test_days = panel.groupby('date').is_test.first()
    sales[test_days.reindex(sales.index).to_numpy()] = np.nan   # ventes inconnues sur le test
    closed_store = (sales < min_sales_ratio * roll_med(sales)).fillna(False)
    jan1 = (promo.index.month == 1) & (promo.index.day == 1)
    ref = roll_med(promo)
    gaps = (promo <= max_ratio * ref) & (ref >= min_ref) & ~closed_store
    gaps[jan1] = False
    return gaps


def fix_promo_gaps(panel, **kw):
    """Remplace `onpromotion` des magasin-jours non enregistrés par une interpolation
    entre les jours voisins de la même série. Ajoute la colonne booléenne `promo_gap`."""
    gaps = promo_gap_days(panel, **kw).stack().rename('promo_gap').reset_index()
    panel = panel.drop(columns='promo_gap', errors='ignore').merge(gaps, on=['date', 'store_nbr'], how='left')
    panel['promo_gap'] = panel.promo_gap.fillna(False).astype(bool)
    promo = panel.onpromotion.where(~panel.promo_gap)
    panel['onpromotion'] = (promo.groupby([panel.store_nbr, panel.family])
                            .transform(lambda s: s.interpolate(limit_direction='both'))
                            .fillna(0))
    return panel.sort_values(['date', 'store_nbr', 'family'], ignore_index=True)
