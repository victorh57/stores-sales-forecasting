"""Métrique, découpage de validation et détection des fermetures imprévisibles."""
import numpy as np
import pandas as pd

HORIZON = 16
TRAIN_END = pd.Timestamp('2017-08-15')            # dernier jour connu
VAL_START = TRAIN_END - pd.Timedelta(days=HORIZON - 1)   # 2017-07-31
VAL_END = TRAIN_END
FIT_END = VAL_START - pd.Timedelta(days=1)        # 2017-07-30 : fin de l'entraînement en validation


def window_name(fit_end, horizon=HORIZON):
    """Nom lisible de la fenêtre qui suit `fit_end`, ex. '2017-07-31 → 08-15'."""
    start, end = fit_end + pd.Timedelta(days=1), fit_end + pd.Timedelta(days=horizon)
    return f'{start:%Y-%m-%d} → {end:%m-%d}'


# Validation sur plusieurs fenêtres de 16 jours : {nom: fin de l'entraînement}.
# - les 4 dernières quinzaines connues de 2017, consécutives (stabilité du score) ;
# - la même période que le test un an plus tôt (16 → 31/08/2016).
_BACKTEST_ENDS = [FIT_END - pd.Timedelta(days=k * HORIZON) for k in range(4)] + [TRAIN_END - pd.DateOffset(years=1)]
BACKTEST_FIT_ENDS = {window_name(fe): fe for fe in _BACKTEST_ENDS}


def rmsle(y_true, y_pred):
    """RMSLE de la compétition, sur des ventes à l'échelle d'origine."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def rmse_log(y_log_true, y_log_pred):
    """Même métrique, quand cible et prévision sont déjà en log1p."""
    d = np.clip(np.asarray(y_log_pred, dtype=float), 0, None) - np.asarray(y_log_true, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))


def unforeseen_closures(df, horizon, fit_end):
    """Jours de fermeture imprévisibles dans `horizon` (masque booléen aligné sur ses lignes).

    Un magasin-jour de l'horizon est une fermeture imprévisible si toutes les familles du magasin
    y vendent 0, alors que le magasin vendait encore le dernier jour connu (`fit_end`) : la fermeture
    commence après la fin de l'entraînement et aucun modèle ne peut la voir venir. Un magasin déjà
    fermé à `fit_end` (ex. magasin 18 le 15/08/2016) ou pas encore ouvert n'est pas concerné :
    ces jours-là restent dans le score, puisqu'un modèle pourrait les prévoir.
    Seuls les jours fermés sont signalés, pas le reste de la fenêtre.
    """
    store_day = horizon.groupby(['store_nbr', 'date']).y.sum()
    last_day = df[df.date == fit_end].groupby('store_nbr').y.sum()
    open_at_end = last_day.reindex(store_day.index.get_level_values('store_nbr')).to_numpy() > 0
    closed = pd.Series((store_day.to_numpy() == 0) & open_at_end, index=store_day.index)
    keys = pd.MultiIndex.from_frame(horizon[['store_nbr', 'date']])
    return pd.Series(closed.reindex(keys, fill_value=False).to_numpy(dtype=bool), index=horizon.index)


def window_scores(horizon, closure_mask):
    """Scores d'une fenêtre : toutes lignes, et hors fermetures imprévisibles."""
    keep = ~closure_mask
    return {
        'RMSLE': rmse_log(horizon.y[keep], horizon.pred_log[keep]),
        'RMSLE toutes lignes': rmse_log(horizon.y, horizon.pred_log),
        'part exclue': float(closure_mask.mean()),
    }
