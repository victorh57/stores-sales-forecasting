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


LONG_START = pd.Timestamp('2013-01-01')     # début des données brutes (historique long, notebook 17)
PROMO_START = pd.Timestamp('2014-04-01')    # premier jour où des promotions sont enregistrées


def build_panel(train, test, start=CLEAN_START, fix_promo=True, known_until=None, mask_dead=False,
                promo_start=None):
    """Grille complète date × magasin × famille, de `start` à la fin du test.

    Colonnes : date, store_nbr, family, sales (NaN sur le test et les jours fermés),
    onpromotion, closed (25 décembre, absent des données), is_test, id, et `promo_gap`
    si `fix_promo` (promotions non enregistrées, corrigées par `fix_promo_gaps`).

    `known_until` : dernier jour dont les ventes sont supposées connues au moment de prévoir
    (par défaut la fin de `train`). En validation, passer la fin de la période d'entraînement,
    pour que la correction des promotions ne lise pas les ventes de la validation.
    Attention : un panel construit ainsi ne doit pas servir à entraîner le modèle final
    (les jours après `known_until` n'y ont pas le contrôle des fermetures) ; le reconstruire
    avec la valeur par défaut avant de réentraîner sur tout l'historique.

    Historique long (départ `LONG_START`, notebook 17) :
    - `mask_dead` : ventes des mois où une famille ne vend rien dans aucun magasin mises à NaN (`mask_dead_months` :
      ventes non enregistrées, faux zéros) ;
    - `promo_start` : promotions mises à NaN avant cette date (ex. `PROMO_START` : avant, 0 veut dire « inconnu »).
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
    if promo_start is not None:
        panel.loc[panel.date < pd.Timestamp(promo_start), 'onpromotion'] = np.nan
    # sales reste NaN les 25/12 : jour sans information, ignoré dans les moyennes glissantes
    panel = panel.sort_values(['date', 'store_nbr', 'family'], ignore_index=True)
    if mask_dead:
        panel = mask_dead_months(panel, known_until)
    return fix_promo_gaps(panel, known_until=known_until) if fix_promo else panel


def mask_dead_months(panel, known_until=None):
    """Ventes mises à NaN pour les mois (calendaires) où une famille ne vend rien dans aucun magasin.

    Avant juin 2015, 12 familles ont des mois entiers à zéro partout (ventes non enregistrées, cf. notebook 01) :
    ce ne sont pas de vraies absences de vente. Seuls les mois entièrement connus (≤ `known_until`, par défaut le
    dernier jour hors test) sont examinés : la fenêtre de validation et le test ne sont jamais touchés."""
    known_until = _resolve_known_until(panel, known_until)
    month = panel.date.dt.to_period('M')
    complete = month.dt.end_time.dt.normalize() <= known_until       # mois entièrement connu
    tot = panel[complete].groupby([month[complete], panel.family[complete]]).sales.sum(min_count=1)
    dead = tot.index[tot.eq(0).to_numpy()]
    out = panel.copy()
    out.loc[pd.MultiIndex.from_arrays([month, out.family]).isin(dead), 'sales'] = np.nan
    return out


KEYS = ['date', 'store_nbr', 'family']


def _special_days(index):
    """1er janvier et 25 décembre : magasins fermés ou presque, absence de promotion réelle."""
    return ((index.month == 1) & (index.day == 1)) | ((index.month == 12) & (index.day == 25))


def _resolve_known_until(panel, known_until):
    """Par défaut : dernier jour hors test (les ventes du test sont inconnues)."""
    if known_until is not None:
        return pd.Timestamp(known_until)
    if 'is_test' in panel:
        return panel.loc[~panel.is_test.astype(bool), 'date'].max()
    return panel.loc[panel.sales.notna(), 'date'].max()


def _check_complete_grid(panel):
    """La correction travaille sur des matrices dates × séries : le panel doit être une grille complète."""
    if panel.duplicated(KEYS).any():
        raise ValueError('panel : plusieurs lignes pour un même (date, store_nbr, family)')
    expected = panel.date.nunique() * panel.store_nbr.nunique() * panel.family.nunique()
    if len(panel) != expected:
        raise ValueError(f'panel incomplet : {len(panel)} lignes au lieu de {expected} '
                         '(toutes les combinaisons date × magasin × famille sont nécessaires, cf. build_panel)')


def promo_gap_days(panel, known_until=None, window=15, min_ref=20, max_ratio=0.05,
                   min_sales_ratio=0.2, max_run=3):
    """Magasin-jours où les promotions n'ont pas été enregistrées (matrice booléenne dates × magasins).

    Signature observée dans les données : *toutes* les familles du magasin passent à 0 promotion
    (ou presque : le 17/08/2017, 1 promotion contre 500 la veille) le même jour, alors que le
    magasin en a d'habitude, et sans baisse des ventes. Un magasin-jour est retenu si :

    - ses promotions totales sont ≤ `max_ratio` × leur médiane glissante centrée sur `window` jours,
      et cette médiane est ≥ `min_ref` (les promotions sont connues à l'avance, test compris) ;
    - ce n'est ni un 1er janvier ni un 25 décembre ;
    - si ses ventes sont connues (jour ≤ `known_until`), elles ne sont pas effondrées :
      ≥ `min_sales_ratio` × la médiane des 28 jours *précédents* (ou, au tout début du panel,
      la médiane centrée des jours connus). Sinon c'est une vraie fermeture (ex. magasin 43 du
      14 au 17/11/2016), où l'absence de promotion est réelle. Après `known_until`, les ventes
      sont inconnues et ce contrôle ne s'applique pas, comme sur le test ;
    - la baisse de promotions dure au plus `max_run` jours consécutifs (longueur mesurée avant
      toute exclusion, pour qu'un jour exclu ne coupe pas un long arrêt en morceaux courts) :
      les trous observés durent 1 ou 2 jours, une suite plus longue est un vrai arrêt.

    `known_until` vaut par défaut le dernier jour hors test.
    """
    known_until = _resolve_known_until(panel, known_until)
    promo = panel.pivot_table(index='date', columns='store_nbr', values='onpromotion', aggfunc='sum')
    sales = panel.pivot_table(index='date', columns='store_nbr', values='sales',
                              aggfunc=lambda s: s.sum(min_count=1), dropna=False)
    special = _special_days(promo.index)
    sales[special | (sales.index > known_until)] = np.nan
    sales_ref = (sales.shift(1).rolling(28, min_periods=7).median()
                 .fillna(sales.rolling(window, center=True, min_periods=3).median()))
    collapsed = (sales < min_sales_ratio * sales_ref).fillna(False)

    ref = (promo.where(~np.broadcast_to(special[:, None], promo.shape))
           .rolling(window, center=True, min_periods=5).median())
    low = (promo <= max_ratio * ref) & (ref >= min_ref)
    run_id = (low != low.shift()).cumsum()
    run_len = low.apply(lambda c: c.groupby(run_id[c.name]).transform('size'))

    gaps = low & (run_len <= max_run) & ~collapsed
    gaps[special] = False
    return gaps


def fix_promo_gaps(panel, known_until=None, window=15, **kw):
    """Remplace `onpromotion` des magasin-jours non enregistrés, pour chaque série, par la médiane
    des jours valides voisins (fenêtre centrée de `window` jours, hors trous, 1er janvier et
    25 décembre), arrondie à l'entier. Testée sur des jours normaux masqués, cette médiane
    reconstitue mieux la promo qu'une interpolation entre la veille et le lendemain.

    `panel` doit être une grille complète date × magasin × famille (comme celle de `build_panel`),
    dans n'importe quel ordre. Renvoie le panel trié par date, magasin, famille, avec la colonne
    booléenne `promo_gap`."""
    _check_complete_grid(panel)
    panel = panel.drop(columns='promo_gap', errors='ignore').sort_values(KEYS, ignore_index=True)
    gaps = promo_gap_days(panel, known_until=known_until, window=window, **kw)

    P = panel.pivot(index='date', columns=['store_nbr', 'family'], values='onpromotion')
    G = gaps.reindex(index=P.index, columns=P.columns.get_level_values(0)).fillna(False).to_numpy(dtype=bool)
    valid = P.where(~G & ~_special_days(P.index)[:, None])
    fill = valid.rolling(window, center=True, min_periods=3).median()
    fill = fill.fillna(valid.rolling(4 * window, center=True, min_periods=1).median()).fillna(0)
    fixed = P.where(~G, fill.round())

    # P est trié comme le panel (date, puis magasin, puis famille) : on le vérifie sur les 3 clés
    n_series = P.shape[1]
    same_order = ((panel.date.to_numpy() == np.repeat(P.index.to_numpy(), n_series)).all()
                  and (panel.store_nbr.to_numpy() == np.tile(P.columns.get_level_values(0), len(P))).all()
                  and (panel.family.to_numpy() == np.tile(P.columns.get_level_values(1), len(P))).all())
    if not same_order:
        raise RuntimeError('ordre du panel et de la matrice des promotions différent')
    panel['onpromotion'] = fixed.to_numpy().ravel()
    panel['promo_gap'] = G.ravel()
    return panel
