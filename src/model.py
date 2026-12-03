"""Entraînement et prévision du gradient boosting global, partagés par la validation et la soumission."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .evaluate import HORIZON
from .features import CATEGORICAL, feature_columns

TRAIN_START = pd.Timestamp('2015-08-15')   # les premières semaines du panel servent à calculer les retards
DEAD_WINDOW = 28                           # jours sans vente avant la fin de l'historique → prévision 0

PARAMS = dict(learning_rate=0.05, max_iter=600, max_leaf_nodes=127, min_samples_leaf=100,
              l2_regularization=1.0, early_stopping=False)


EARTHQUAKE = (pd.Timestamp('2016-04-16'), pd.Timestamp('2016-05-15'))   # séisme de Manabí et ventes d'aide


def store_closure_days(df, fit_end):
    """Magasin-jours fermés de l'historique (≤ `fit_end`) : toutes les familles du magasin à 0 vente,
    alors que le magasin a déjà vendu avant. Les 1er janvier (fermeture normale) ne comptent pas,
    les 25/12 sont absents des données. Renvoie un DataFrame (store_nbr, date) des jours fermés."""
    past = df[(df.date <= fit_end) & df.y.notna()]
    sd = past.groupby(['date', 'store_nbr']).y.sum().unstack()
    closed = (sd == 0) & (sd > 0).cummax().shift(1, fill_value=False)
    closed &= ~((closed.index.month == 1) & (closed.index.day == 1))[:, None]
    out = closed.stack()
    return out[out].index.to_frame(index=False)[['store_nbr', 'date']]


def mask_closure_sales(panel, known_until):
    """Copie du panel où les ventes des jours de fermeture de magasin (`store_closure_days`, jours
    ≤ `known_until`) deviennent NaN, au lieu de 0.

    À appliquer avant `build_features` : les retards et moyennes glissantes ne lisent plus ces faux zéros
    (ex. `lag_364` du magasin 18 sur le test, fermé du 15/08 au 02/12/2016), et les lignes fermées
    disparaissent de l'entraînement (cible NaN), comme avec `exclude=anomalous_rows`.
    Les jours postérieurs à `known_until` (fenêtre de validation) ne sont pas touchés."""
    known_until = pd.Timestamp(known_until)
    days = store_closure_days(panel.assign(y=np.log1p(panel.sales)), known_until)
    out = panel.copy()
    keys = pd.MultiIndex.from_frame(out[['store_nbr', 'date']])
    out.loc[keys.isin(pd.MultiIndex.from_frame(days)), 'sales'] = np.nan
    return out


def anomalous_rows(df, fit_end, closures=True, after_reopen=0, periods=()):
    """Masque des lignes de `df` à retirer de l'entraînement (aligné sur l'index de `df`) :

    - `closures` : jours de fermeture d'un magasin (`store_closure_days`) ;
    - `after_reopen` : en plus, les `after_reopen` jours qui suivent la fin de chaque fermeture, dont les
      variables de retard lisent encore les zéros de la fermeture ;
    - `periods` : périodes (début, fin) retirées pour tous les magasins (ex. `EARTHQUAKE`).
    Seuls les jours ≤ `fit_end` servent à détecter les fermetures."""
    mask = pd.Series(False, index=df.index)
    if closures:
        days = store_closure_days(df, fit_end)
        if after_reopen > 0 and len(days):
            days = pd.concat([days.assign(date=days.date + pd.Timedelta(days=k))
                              for k in range(after_reopen + 1)]).drop_duplicates()
        keys = pd.MultiIndex.from_frame(df[['store_nbr', 'date']])
        mask |= keys.isin(pd.MultiIndex.from_frame(days))
    for start, end in periods:
        mask |= (df.date >= start) & (df.date <= end)
    return mask


def training_rows(df, fit_end, exclude=None, train_start=None):
    """Lignes d'entraînement : à partir de `train_start` (par défaut `TRAIN_START`), hors 25/12, hors jours
    antérieurs à la première vente de la série.
    `exclude` : fonction (df, fit_end) → masque booléen des lignes à retirer en plus (cf. `anomalous_rows`)."""
    start = TRAIN_START if train_start is None else pd.Timestamp(train_start)
    m = (df.date >= start) & (df.date <= fit_end) & ~df.closed & df.has_sold & df.y.notna()
    if exclude is not None:
        m &= ~exclude(df, fit_end)
    return df[m]


def dead_series(df, fit_end, window=DEAD_WINDOW):
    """Séries sans aucune vente sur les `window` derniers jours connus (index magasin × famille)."""
    recent = df[(df.date > fit_end - pd.Timedelta(days=window)) & (df.date <= fit_end)]
    return recent.groupby(['store_nbr', 'family']).y.apply(lambda s: s.fillna(0).sum() == 0)


def _offset(rows, offset):
    """Valeur de référence soustraite à la cible (0 si `offset` vaut None ou si la colonne est vide)."""
    return 0.0 if offset is None else rows[offset].fillna(0).to_numpy()


def fit(df, fit_end, seed=0, features=None, exclude=None, params=None, offset=None, train_days=None,
        half_life=None, target='log', train_start=None):
    """Entraîne le gradient boosting jusqu'à `fit_end`, sur `features` (par défaut toutes les variables).
    Le modèle retient ses variables (`feature_names_in_`), réutilisées par `predict`.
    `exclude` : lignes d'entraînement à retirer (cf. `training_rows`).
    `params` : hyperparamètres qui remplacent ceux de `PARAMS` (ex. `{'learning_rate': 0.03}`).
    `offset` : nom d'une colonne (ex. 'mean_14') ; le modèle apprend alors la cible relative
    `y − offset` (offset manquant → 0), et `predict` rajoute l'offset (retenu dans `model.offset_`).
    `train_days` : n'entraîner que sur les `train_days` derniers jours avant `fit_end` (en plus de `TRAIN_START`).
    `half_life` : pondération des lignes selon leur ancienneté, poids 0,5 ** (âge en jours / half_life)
    (1 pour le jour `fit_end`).
    `target` : 'log' (défaut, perte quadratique sur y = log1p(ventes)) ou 'poisson' (perte de Poisson sur les ventes
    brutes, prévision ramenée en log1p par `predict` ; incompatible avec `offset`).
    `train_start` : premier jour d'entraînement (par défaut `TRAIN_START` ; historique long : cf. notebook 17)."""
    if target not in ('log', 'poisson'):
        raise ValueError(f"target doit valoir 'log' ou 'poisson' : {target}")
    if target == 'poisson' and offset is not None:
        raise ValueError("la cible relative (offset) n'est pas compatible avec target='poisson'")
    features = feature_columns(df) if features is None else list(features)
    rows = training_rows(df, fit_end, exclude, train_start)
    if train_days is not None:
        rows = rows[rows.date > fit_end - pd.Timedelta(days=train_days)]
    weight = None
    if half_life is not None:
        weight = 0.5 ** ((fit_end - rows.date).dt.days.to_numpy() / half_life)
    loss = {'loss': 'poisson'} if target == 'poisson' else {}
    model = HistGradientBoostingRegressor(
        **{**PARAMS, **loss, **(params or {})},
        categorical_features=[c in CATEGORICAL for c in features], random_state=seed)
    y = np.expm1(rows.y) if target == 'poisson' else rows.y - _offset(rows, offset)
    model.fit(rows[features], y, sample_weight=weight)
    model.offset_, model.target_ = offset, target
    return model


def horizon_rows(df, fit_end):
    """Les 16 jours qui suivent `fit_end`."""
    return df[(df.date > fit_end) & (df.date <= fit_end + pd.Timedelta(days=HORIZON))].copy()


def closed_stores(df, fit_end):
    """Magasins fermés le dernier jour connu : 0 vente sur toutes leurs familles le jour `fit_end`,
    alors qu'ils ont déjà vendu avant (un magasin pas encore ouvert relève de la règle des séries mortes).
    Ne s'applique pas si `fit_end` est un 1er janvier ou un 25 décembre (fermetures d'un jour normales).

    Dans l'historique (2014-2017), 5 des 8 fermetures de magasin ont duré de 38 à 110 jours
    (ex. magasin 18 à partir du 15/08/2016) et 3 de 1 à 4 jours : prévoir 0 sur tout l'horizon a raison
    dans la majorité des cas et évite alors une erreur très coûteuse (cf. notebook 04)."""
    if (fit_end.month, fit_end.day) in {(1, 1), (12, 25)}:
        return set()
    last = df[df.date == fit_end].groupby('store_nbr').y.sum()
    sold_before = df[df.date < fit_end].groupby('store_nbr').y.max() > 0
    return set(last.index[(last == 0) & sold_before.reindex(last.index, fill_value=False)])


def apply_dead_rule(df, horizon, pred, fit_end, closed_store_rule=True):
    """Prévision 0 pour :
    - les séries sans vente sur les `DEAD_WINDOW` derniers jours connus (une série absente de cette
      période, sans ligne, n'est pas considérée comme morte) ;
    - si `closed_store_rule`, toutes les séries des magasins fermés le dernier jour connu (`closed_stores`)."""
    keys = pd.MultiIndex.from_frame(horizon[['store_nbr', 'family']])
    zero = dead_series(df, fit_end).reindex(keys, fill_value=False).to_numpy(dtype=bool)
    if closed_store_rule:
        zero = zero | horizon.store_nbr.isin(closed_stores(df, fit_end)).to_numpy()
    return np.where(zero, 0.0, pred)


def predict(model, df, fit_end, closed_store_rule=True):
    """Prévision en log1p des 16 jours suivant `fit_end`, règles des zéros appliquées.
    Renvoie les lignes de l'horizon avec une colonne `pred_log`."""
    horizon = horizon_rows(df, fit_end)
    raw_pred = model.predict(horizon[list(model.feature_names_in_)])
    if getattr(model, 'target_', 'log') == 'poisson':
        raw_pred = np.log1p(np.clip(raw_pred, 0, None))
    pred = np.clip(raw_pred + _offset(horizon, getattr(model, 'offset_', None)), 0, None)
    horizon['pred_log'] = apply_dead_rule(df, horizon, pred, fit_end, closed_store_rule)
    return horizon


def gbm(seed=0, closed_store_rule=True, features=None, exclude=None, params=None, offset=None, **fit_kw):
    """Le gradient boosting, sous la forme attendue par `backtest` : (df, fit_end) → horizon prévu.
    `features` : liste de variables, ou fonction df → liste (ex. `lambda df: features_without(df, 'fêtes')`).
    `fit_kw` : autres options de `fit` (`train_days`, `half_life`, `target`, `train_start`)."""
    def run(df, fit_end):
        cols = features(df) if callable(features) else features
        model = fit(df, fit_end, seed=seed, features=cols, exclude=exclude, params=params, offset=offset, **fit_kw)
        return predict(model, df, fit_end, closed_store_rule)
    return run


def baseline(df, fit_end):
    """Référence simple : moyenne de log1p(ventes) sur les 14 derniers jours connus + écart moyen
    du jour de la semaine sur les 8 dernières semaines, par série. Règle des zéros appliquée."""
    key = ['store_nbr', 'family']
    Y = df[df.date <= fit_end].pivot(index='date', columns=key, values='y')
    level = Y.iloc[-14:].mean()
    last8w = Y.iloc[-56:]
    dow_off = (last8w.groupby(last8w.index.day_of_week).mean() - last8w.mean()).stack(key, future_stack=True)
    horizon = horizon_rows(df, fit_end)
    pred = (level.reindex(pd.MultiIndex.from_frame(horizon[key])).to_numpy()
            + dow_off.reindex(pd.MultiIndex.from_arrays([horizon.date.dt.day_of_week, horizon.store_nbr,
                                                          horizon.family])).fillna(0).to_numpy())
    horizon['pred_log'] = apply_dead_rule(df, horizon, np.clip(np.nan_to_num(pred), 0, None), fit_end)
    return horizon


def backtest(raw, fit_ends, build_df, models, verbose=True):
    """Évalue des modèles sur plusieurs fenêtres de 16 jours.

    - `fit_ends` : {nom de la fenêtre: fin de l'entraînement} (cf. `evaluate.BACKTEST_FIT_ENDS`) ;
    - `build_df(raw, fit_end)` construit les variables en ne supposant connues que les ventes jusqu'à
      `fit_end` (correction des promotions comprise). Appelée une seule fois par fenêtre ;
    - `models` : {nom: fonction (df, fit_end) → lignes de l'horizon avec une colonne `pred_log`},
      par exemple `{'boosting': gbm(seed=0), 'référence': baseline}`.

    Renvoie (scores, prévisions). `scores` a une ligne par (modèle, fenêtre) : la RMSLE hors fermetures
    imprévisibles (celle qui sert à comparer des modèles), la RMSLE toutes lignes et la part de lignes
    exclues. `prévisions` concatène les horizons, avec les colonnes `model`, `window` et
    `unforeseen_closure`. Si `verbose`, affiche une ligne par (fenêtre, modèle) terminé, pour suivre l'avancement."""
    import time
    from .evaluate import unforeseen_closures, window_scores
    rows, preds = [], []
    start, done, total = time.time(), 0, len(fit_ends) * len(models)
    for window, fit_end in fit_ends.items():
        df = build_df(raw, fit_end)
        for name, model in models.items():
            h = model(df, fit_end)
            closure = unforeseen_closures(df, h, fit_end)
            rows.append({'model': name, 'window': window, **window_scores(h, closure)})
            done += 1
            if verbose:
                print(f'[{done}/{total}, {(time.time() - start) / 60:.0f} min] {window} · {name} : '
                      f"RMSLE {rows[-1]['RMSLE']:.4f}", flush=True)
            preds.append(h.assign(model=name, window=window, unforeseen_closure=closure))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


# --- Modèles par horizon ------------------------------------------------------------------------

# Groupes de jours de l'horizon : chaque groupe a son modèle, dont les variables ont un retard
# minimum égal au dernier jour du groupe (les jours 1-4 utilisent les ventes jusqu'à J−4, etc.).
HORIZON_GROUPS = [(1, 4), (5, 8), (9, 12), (13, 16)]


def gbm_by_horizon(raw, build_df_lag, seed=0, groups=HORIZON_GROUPS, closed_store_rule=True, exclude=None,
                   params=None, features=None, offset=None, **fit_kw):
    """Un gradient boosting par groupe de jours de l'horizon, sous la forme attendue par `backtest`.

    `build_df_lag(raw, fit_end, min_lag)` construit les variables avec le retard minimum demandé
    (ventes supposées connues jusqu'à `fit_end`). Pour le groupe (a, b), le modèle est entraîné sur
    les variables de retard minimum b, puis ne prévoit que les jours fit_end + a … fit_end + b :
    aucune variable ne lit de vente postérieure à `fit_end`. Tous les groupes sont construits par
    `build_df_lag` ; le df reçu de `backtest` ne sert qu'à définir les lignes de l'horizon.
    `features` : fonction df → liste de variables (les noms des retards changent d'un groupe à l'autre).
    `fit_kw` : autres options de `fit` (`train_days`, `half_life`, `target`, `train_start`)."""
    keys = ['date', 'store_nbr', 'family']
    covered = sorted(d for a, b in groups for d in range(a, b + 1))
    if covered != list(range(1, HORIZON + 1)):
        raise ValueError(f'les groupes doivent couvrir chaque jour de 1 à {HORIZON} une seule fois : {groups}')

    def run(df, fit_end):
        parts = []
        for a, b in groups:
            dfg = build_df_lag(raw, fit_end, b)
            cols = features(dfg) if features is not None else None
            model = fit(dfg, fit_end, seed=seed, features=cols, exclude=exclude, params=params, offset=offset,
                        **fit_kw)
            h = predict(model, dfg, fit_end, closed_store_rule)
            day = (h.date - fit_end).dt.days
            parts.append(h.loc[(day >= a) & (day <= b), keys + ['pred_log']].assign(horizon_group=f'{a}-{b}'))
            del dfg
        horizon = horizon_rows(df, fit_end)
        out = horizon.merge(pd.concat(parts), on=keys, how='left', validate='one_to_one')
        if out.pred_log.isna().any():
            raise RuntimeError('prévision manquante pour certaines lignes de l\'horizon')
        out.index = horizon.index
        return out
    return run
