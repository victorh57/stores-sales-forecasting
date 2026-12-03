"""Variables explicatives des modèles globaux directs.

Toutes les variables qui dépendent des ventes ont un retard d'au moins `min_lag` jours.
Par défaut, min_lag = 16 : un seul modèle sert alors pour tout l'horizon, puisque le jour J+16 du test
n'a pas accès à des ventes plus récentes que le 2017-08-15. Un df construit avec min_lag = h < 16 ne vaut
que pour prévoir les jours 1 à h après la fin de l'historique (modèles par horizon, cf. src/model.py) :
l'utiliser pour des jours plus lointains ferait lire des ventes inconnues.
"""
import numpy as np
import pandas as pd

from .evaluate import HORIZON

WINDOWS = [7, 14, 28, 56, 112]


def lag_set(min_lag=HORIZON):
    """Retards utilisés pour un retard minimum donné : les 6 premiers jours possibles, puis les
    multiples de 7 jusqu'à 63, et un an (364). Pour min_lag = 16 : 16…21, 28, 35, …, 63, 364."""
    if min_lag < 1:
        raise ValueError(f'min_lag doit être ≥ 1 (sinon les variables lisent la vente du jour prévu) : {min_lag}')
    first = list(range(min_lag, min_lag + 6))
    weekly = [7 * k for k in range(1, 10) if min_lag + 5 < 7 * k <= 63]
    return first + weekly + [364]


def dow_lag_set(min_lag=HORIZON):
    """Les 8 premiers multiples de 7 ≥ min_lag : même jour de la semaine que le jour prévu."""
    start = 7 * max(1, -(-min_lag // 7))
    return [start + 7 * k for k in range(8)]


LAGS = lag_set()            # [16, 17, 18, 19, 20, 21, 28, 35, 42, 49, 56, 63, 364]
DOW_LAGS = dow_lag_set()    # [21, 28, 35, 42, 49, 56, 63, 70]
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


def build_features(panel, stores, holidays, min_lag=HORIZON):
    """Ajoute au panel (trié date, magasin, famille) la cible log1p et les variables.

    `min_lag` : retard minimum (en jours) de toutes les variables issues des ventes. Avec 16 (défaut),
    un seul modèle sert pour les 16 jours de l'horizon. Avec h < 16, les variables ne sont valables
    que pour prévoir les jours 1 à h après la fin de l'historique (modèles par horizon, cf. src/model.py).
    Les noms des retards suivent leur valeur réelle (lag_4, lag_5…)."""
    lags, dow_lags = lag_set(min_lag), dow_lag_set(min_lag)
    df = panel[['date', 'store_nbr', 'family', 'sales', 'onpromotion',
                'closed', 'is_test', 'id']].copy()
    df['y'] = np.log1p(df.sales)

    Y = _wide(df, 'y')
    P = np.log1p(_wide(df, 'onpromotion'))
    assert len(Y.index) * Y.shape[1] == len(df)

    feats = {}
    for lag in lags:
        feats[f'lag_{lag}'] = Y.shift(lag)
    base = Y.shift(min_lag)
    for w in WINDOWS:
        feats[f'mean_{w}'] = base.rolling(w, min_periods=1).mean()
    feats['std_28'] = base.rolling(28, min_periods=2).std()
    feats['zero_frac_28'] = (base == 0).rolling(28, min_periods=1).mean()
    dow = pd.concat([Y.shift(l) for l in dow_lags], keys=dow_lags)
    feats['dow_mean_8w'] = dow.groupby(level=1).mean()
    feats['dow_ratio_8w'] = feats['dow_mean_8w'] - base.rolling(56, min_periods=1).mean()
    # promotions : connues à l'avance, y compris sur le test
    feats['promo'] = P
    feats['promo_vs_past'] = P - P.shift(min_lag).rolling(56, min_periods=1).mean()
    feats['promo_next_7'] = P[::-1].rolling(7, min_periods=1).mean()[::-1]
    # date de la première vente de chaque série (ouverture tardive du magasin)
    first_sale = (Y > 0).cummax()
    feats['opened'] = first_sale.shift(min_lag).fillna(False).astype('int8')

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


# Groupes de variables, pour les études d'ablation (retirer un groupe et mesurer l'effet)
FEATURE_GROUPS = {
    'retards': [f'lag_{l}' for l in LAGS],
    'moyennes glissantes': [f'mean_{w}' for w in WINDOWS] + ['std_28', 'zero_frac_28'],
    'profil jour de semaine': ['dow_mean_8w', 'dow_ratio_8w'],
    'promotions': ['promo', 'promo_vs_past', 'promo_next_7'],
    'calendrier': ['dayofweek', 'day', 'month', 'dayofyear', 'payday', 'days_from_payday'],
    'fêtes': ['nat_holiday', 'nat_event', 'work_day', 'nat_type', 'local_holiday'],
    'description du magasin': ['city', 'state', 'type', 'cluster'],
    'identifiants': ['store_nbr', 'family'],
    'ouverture': ['opened'],
}


def features_without(df, *groups):
    """Variables de `df` sans celles des groupes indiqués (cf. FEATURE_GROUPS).
    Le groupe 'retards' retire toutes les colonnes lag_*, quel que soit le retard minimum du df."""
    drop = {c for g in groups for c in FEATURE_GROUPS[g]}
    if 'retards' in groups:
        drop |= {c for c in df.columns if c.startswith('lag_')}
    return [c for c in feature_columns(df) if c not in drop]


# --- Variables expérimentales (non utilisées par le modèle par défaut) ---------------------------

EXTRA_GROUPS = {
    'agrégats': ['fam_mean_14', 'fam_trend', 'store_mean_14', 'store_trend'],
    'an dernier': ['ly_level', 'ly_ramp'],
    'pétrole': ['oil', 'oil_vs_28'],
    'transactions': ['trans_mean_14', 'trans_trend'],
    'niveau': ['ewm_7', 'ewm_14', 'ewm_28', 'median_28', 'nonzero_mean_28'],
}
EXTRA_FEATURES = [c for cols in EXTRA_GROUPS.values() for c in cols]


def add_extra_features(df, raw, groups=tuple(EXTRA_GROUPS), min_lag=HORIZON):
    """Ajoute à `df` (sortie de build_features) les variables des groupes expérimentaux demandés.

    - agrégats : moyenne de log1p(ventes) de la famille sur tous les magasins (et du magasin sur toutes
      les familles), sur 14 jours à partir de J−16, et tendance (moyenne 7 j − moyenne 28 j) ;
    - an dernier : niveau lissé autour de J−364 (7 jours centrés), et évolution l'an dernier entre
      l'équivalent du dernier jour connu (14 jours avant J−380) et le jour prévu (J−364) ;
    - pétrole : prix du jour (connu à l'avance, test compris, complété sur les jours non cotés)
      et écart à sa moyenne des 28 jours précédents ;
    - transactions : log1p du nombre de tickets du magasin, moyenne sur 14 jours à partir de J−16,
      et tendance ;
    - niveau : estimations plus robustes du niveau récent de la série à partir de J−16 : moyennes
      exponentielles (demi-vies 7, 14 et 28 jours), médiane sur 28 jours, moyenne des jours avec vente sur 28 jours.
    Les retards « J−16 » ci-dessus valent pour min_lag = 16 (défaut) : passer le même `min_lag` que
    build_features. Ces variables ne lisent aucune vente plus récente que J−min_lag.
    """
    df = df.sort_values(['date', 'store_nbr', 'family'], ignore_index=True)
    Y = df.pivot(index='date', columns=['store_nbr', 'family'], values='y')
    stores, fams = Y.columns.get_level_values(0), Y.columns.get_level_values(1)
    assert len(Y) * Y.shape[1] == len(df)
    out = {}
    lag_set(min_lag)   # vérifie min_lag ≥ 1
    base = Y.shift(min_lag)

    if 'agrégats' in groups:
        for key, lvl, name in [(fams, 1, 'fam'), (stores, 0, 'store')]:
            agg = base.T.groupby(level=lvl).mean().T           # dates × familles (ou magasins)
            m14, m7, m28 = (agg.rolling(w, min_periods=1).mean() for w in (14, 7, 28))
            out[f'{name}_mean_14'] = m14.reindex(columns=key).set_axis(Y.columns, axis=1)
            out[f'{name}_trend'] = (m7 - m28).reindex(columns=key).set_axis(Y.columns, axis=1)

    if 'an dernier' in groups:
        ly = Y.shift(364).rolling(7, center=True, min_periods=3).mean()
        ly_known = Y.shift(364 + min_lag).rolling(14, min_periods=3).mean()
        out['ly_level'] = ly
        out['ly_ramp'] = ly - ly_known

    if 'pétrole' in groups:
        oil = raw['oil'].set_index('date').dcoilwtico.reindex(Y.index).interpolate(limit_direction='both')
        out['oil'] = pd.DataFrame(np.repeat(oil.to_numpy()[:, None], Y.shape[1], axis=1), index=Y.index, columns=Y.columns)
        delta = oil - oil.shift(1).rolling(28, min_periods=5).mean()
        out['oil_vs_28'] = pd.DataFrame(np.repeat(delta.to_numpy()[:, None], Y.shape[1], axis=1), index=Y.index, columns=Y.columns)

    if 'transactions' in groups:
        tr = np.log1p(raw['transactions'].pivot(index='date', columns='store_nbr', values='transactions')
                      .reindex(Y.index))
        tb = tr.shift(min_lag)
        m14, m7, m28 = (tb.rolling(w, min_periods=1).mean() for w in (14, 7, 28))
        out['trans_mean_14'] = m14.reindex(columns=stores).set_axis(Y.columns, axis=1)
        out['trans_trend'] = (m7 - m28).reindex(columns=stores).set_axis(Y.columns, axis=1)

    if 'niveau' in groups:
        for h in (7, 14, 28):
            out[f'ewm_{h}'] = base.ewm(halflife=h, min_periods=1).mean()
        out['median_28'] = base.rolling(28, min_periods=1).median()
        out['nonzero_mean_28'] = base.where(base > 0).rolling(28, min_periods=1).mean()

    for name, w in out.items():
        df[name] = w.to_numpy().ravel()
    return df
