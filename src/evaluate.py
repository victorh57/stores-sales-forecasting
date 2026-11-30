"""Métrique et découpage de validation."""
import numpy as np
import pandas as pd

HORIZON = 16
TRAIN_END = pd.Timestamp('2017-08-15')            # dernier jour connu
VAL_START = TRAIN_END - pd.Timedelta(days=HORIZON - 1)   # 2017-07-31
VAL_END = TRAIN_END
FIT_END = VAL_START - pd.Timedelta(days=1)        # 2017-07-30 : fin de l'entraînement en validation


def rmsle(y_true, y_pred):
    """RMSLE de la compétition, sur des ventes à l'échelle d'origine."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def rmse_log(y_log_true, y_log_pred):
    """Même métrique, quand cible et prévision sont déjà en log1p."""
    d = np.clip(np.asarray(y_log_pred, dtype=float), 0, None) - np.asarray(y_log_true, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))
