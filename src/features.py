"""Variables explicatives pour un modèle global direct à 16 jours.

Toutes les variables qui dépendent des ventes utilisent un retard d'au moins 16 jours :
un seul modèle sert ainsi pour tout l'horizon, puisque le jour J+16 du test n'a pas
accès à des ventes plus récentes que le 2017-08-15.
"""
import numpy as np
import pandas as pd

from .evaluate import HORIZON

LAGS = [16, 17, 18, 19, 20, 21, 28, 35, 42, 49, 56, 63, 364]
WINDOWS = [7, 14, 28, 56, 112]
DOW_LAGS = [21, 28, 35, 42, 49, 56, 63, 70]  # multiples de 7 ≥ 16 : même jour de la semaine
CATEGORICAL = ['store_nbr', 'family', 'type', 'cluster', 'city', 'state', 'nat_type']


def _wide(panel, col):
    """Passage en matrice dates × séries (colonnes triées par magasin puis famille)."""
    return panel.pivot(index='date', columns=['store_nbr', 'family'], values=col)


def _to_long(w):
    return w.to_numpy().ravel()


def holiday_tables(holidays, stores):
    """Fêtes nationales par date, et fêtes locales/régionales par (date, magasin).

    Une ligne `transferred=True` désigne un jour qui n'est finalement *pas* chômé :
    le jour réellement chômé est la ligne `Transfer` correspondante.
    """
    h = holidays[~holidays.transferred].copy()
    off = h.type.isin(['Holiday', 'Transfer', 'Additional', 'Bridge'])

    nat = h[h.locale == 'National']
    nat_tab = pd.DataFrame({
        'nat_holiday': nat[off.loc[nat.index]].groupby('date').size(),
        'nat_event': nat[nat.type == 'Event'].groupby('date').size(),
        'work_day': nat[nat.type == 'Work Day'].groupby('date').size(),
    }).fillna(0).clip(upper=1).astype('int8')
    # type principal du jour, en catégorie (le modèle apprend un effet par type)
    prio = {'Holiday': 0, 'Transfer': 1, 'Additional': 2, 'Bridge': 3, 'Event': 4, 'Work Day': 5}
    nat_type = nat.assign(p=nat.type.map(prio)).sort_values('p').groupby('date').p.first()
    nat_tab['nat_type'] = nat_type.reindex(nat_tab.index).astype('int8')
    nat_tab = nat_tab.reset_index()

    loc = h[off & h.locale.isin(['Local', 'Regional'])]
    loc_city = loc[loc.locale == 'Local'].merge(stores[['store_nbr', 'city']],
                                                left_on='locale_name', right_on='city')
    loc_state = loc[loc.locale == 'Regional'].merge(stores[['store_nbr', 'state']],
                                                    left_on='locale_name', right_on='state')
    loc_tab = (pd.concat([loc_city, loc_state])[['date', 'store_nbr']]
               .drop_duplicates().assign(local_holiday=np.int8(1)))
    return nat_tab, loc_tab


def build_features(panel, stores, holidays):
    """Ajoute au panel (trié date, magasin, famille) la cible log1p et les variables."""
    df = panel[['date', 'store_nbr', 'family', 'sales', 'onpromotion',
                'closed', 'is_test', 'id']].copy()
    df['y'] = np.log1p(df.sales)

    Y = _wide(df, 'y')
    P = np.log1p(_wide(df, 'onpromotion'))
    assert len(Y.index) * Y.shape[1] == len(df)

    feats = {}
    for lag in LAGS:
        feats[f'lag_{lag}'] = Y.shift(lag)
    base = Y.shift(HORIZON)
    for w in WINDOWS:
        feats[f'mean_{w}'] = base.rolling(w, min_periods=1).mean()
    feats['std_28'] = base.rolling(28, min_periods=2).std()
    feats['zero_frac_28'] = (base == 0).rolling(28, min_periods=1).mean()
    dow = pd.concat([Y.shift(l) for l in DOW_LAGS], keys=DOW_LAGS)
    feats['dow_mean_8w'] = dow.groupby(level=1).mean()
    feats['dow_ratio_8w'] = feats['dow_mean_8w'] - base.rolling(56, min_periods=1).mean()
    # promotions : connues à l'avance, y compris sur le test
    feats['promo'] = P
    feats['promo_vs_past'] = P - P.shift(HORIZON).rolling(56, min_periods=1).mean()
    feats['promo_next_7'] = P[::-1].rolling(7, min_periods=1).mean()[::-1]
    # date de la première vente de chaque série (ouverture tardive du magasin)
    first_sale = (Y > 0).cummax()
    feats['opened'] = first_sale.shift(HORIZON).fillna(False).astype('int8')

    for name, w in feats.items():
        df[name] = _to_long(w.reindex(index=Y.index, columns=Y.columns))
    df['has_sold'] = _to_long(first_sale).astype(bool)

    d = df.date.dt
    df['dayofweek'] = d.day_of_week.astype('int8')
    df['day'] = d.day.astype('int8')
    df['month'] = d.month.astype('int8')
    df['dayofyear'] = d.day_of_year.astype('int16')
    df['payday'] = ((d.day == 15) | d.is_month_end).astype('int8')
    df['days_from_payday'] = np.minimum((d.day - 15).abs(),
                                        np.minimum(d.day, d.days_in_month - d.day)).astype('int8')

    st = stores.copy()
    for c in ['type', 'city', 'state']:
        st[c] = st[c].astype('category').cat.codes.astype('int16')
    df = df.merge(st, on='store_nbr', how='left')

    nat_tab, loc_tab = holiday_tables(holidays, stores)
    df = df.merge(nat_tab, on='date', how='left').merge(loc_tab, on=['date', 'store_nbr'], how='left')
    hcols = ['nat_holiday', 'nat_event', 'work_day', 'local_holiday']
    df[hcols] = df[hcols].fillna(0).astype('int8')
    df['nat_type'] = df.nat_type.fillna(-1).astype('int8')

    df['family_name'] = df.family
    df['family'] = df.family.astype('category').cat.codes.astype('int16')
    return df.sort_values(['date', 'store_nbr', 'family'], ignore_index=True)


def feature_columns(df):
    excluded = {'date', 'sales', 'y', 'onpromotion', 'closed', 'is_test', 'id', 'has_sold', 'family_name'}
    return [c for c in df.columns if c not in excluded]
