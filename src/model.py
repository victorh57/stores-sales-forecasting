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


def training_rows(df, fit_end):
    """Lignes d'entraînement : hors 25/12, hors jours antérieurs à la première vente de la série."""
    m = (df.date >= TRAIN_START) & (df.date <= fit_end) & ~df.closed & df.has_sold & df.y.notna()
    return df[m]


def dead_series(df, fit_end, window=DEAD_WINDOW):
    """Séries sans aucune vente sur les `window` derniers jours connus (index magasin × famille)."""
    recent = df[(df.date > fit_end - pd.Timedelta(days=window)) & (df.date <= fit_end)]
    return recent.groupby(['store_nbr', 'family']).y.apply(lambda s: s.fillna(0).sum() == 0)


def fit(df, fit_end, seed=0):
    features = feature_columns(df)
    rows = training_rows(df, fit_end)
    model = HistGradientBoostingRegressor(
        **PARAMS, categorical_features=[c in CATEGORICAL for c in features], random_state=seed)
    model.fit(rows[features], rows.y)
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
    pred = np.clip(model.predict(horizon[feature_columns(df)]), 0, None)
    horizon['pred_log'] = apply_dead_rule(df, horizon, pred, fit_end, closed_store_rule)
    return horizon


def gbm(seed=0, closed_store_rule=True):
    """Le gradient boosting, sous la forme attendue par `backtest` : (df, fit_end) → horizon prévu."""
    return lambda df, fit_end: predict(fit(df, fit_end, seed=seed), df, fit_end, closed_store_rule)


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


def backtest(raw, fit_ends, build_df, models):
    """Évalue des modèles sur plusieurs fenêtres de 16 jours.

    - `fit_ends` : {nom de la fenêtre: fin de l'entraînement} (cf. `evaluate.BACKTEST_FIT_ENDS`) ;
    - `build_df(raw, fit_end)` construit les variables en ne supposant connues que les ventes jusqu'à
      `fit_end` (correction des promotions comprise). Appelée une seule fois par fenêtre ;
    - `models` : {nom: fonction (df, fit_end) → lignes de l'horizon avec une colonne `pred_log`},
      par exemple `{'boosting': gbm(seed=0), 'référence': baseline}`.

    Renvoie (scores, prévisions). `scores` a une ligne par (modèle, fenêtre) : la RMSLE hors fermetures
    imprévisibles (celle qui sert à comparer des modèles), la RMSLE toutes lignes et la part de lignes
    exclues. `prévisions` concatène les horizons, avec les colonnes `model`, `window` et
    `unforeseen_closure`."""
    from .evaluate import unforeseen_closures, window_scores
    rows, preds = [], []
    for window, fit_end in fit_ends.items():
        df = build_df(raw, fit_end)
        for name, model in models.items():
            h = model(df, fit_end)
            closure = unforeseen_closures(df, h, fit_end)
            rows.append({'model': name, 'window': window, **window_scores(h, closure)})
            preds.append(h.assign(model=name, window=window, unforeseen_closure=closure))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
