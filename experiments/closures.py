"""Écart v3 / v2 (notebook 10) : effet des jours de fermeture de magasin sur la validation, et variantes.

Variantes comparées sur les 5 fenêtres de validation :
- « avec fermetures (v2) » : entraînement sur toutes les lignes ;
- « sans fermetures (v3) » : `exclude=anomalous_rows` (référence actuelle) ;
- « fermetures masquées » : ventes des jours de fermeture mises à NaN avant le calcul des variables
  (`mask_closure_sales`) : les retards ne lisent plus ces faux zéros, et les lignes fermées sortent de
  l'entraînement ;
- « sans dayofyear » : v3 sans la variable `dayofyear`, qui permet d'apprendre par cœur un événement daté
  (ex. « magasin 18, fin août → 0 ») ;
- « fermetures masquées, sans dayofyear ».

Lancer depuis la racine du projet :
    .venv\\Scripts\\python experiments\\closures.py                    # retard 16 (≈ 25 min)
    .venv\\Scripts\\python experiments\\closures.py --horizon --variants "sans fermetures (v3)" "..."
Résultats : reports/results/closures_scores[_horizon].csv (scores) et
data/processed/closures_preds[_horizon].pkl (prévisions, non versionnées).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, build_panel                      # noqa: E402
from src.features import build_features, feature_columns        # noqa: E402
from src.evaluate import BACKTEST_FIT_ENDS                      # noqa: E402
from src.model import (backtest, gbm, gbm_by_horizon, anomalous_rows, mask_closure_sales,  # noqa: E402
                       horizon_rows)

RESULTS = ROOT / 'reports' / 'results'
PROCESSED = ROOT / 'data' / 'processed'


def build_df_lag(raw, fit_end, min_lag=16, mask=False):
    panel = build_panel(raw['train'], raw['test'], known_until=fit_end)
    if mask:
        panel = mask_closure_sales(panel, fit_end)
    return build_features(panel, raw['stores'], raw['holidays'], min_lag=min_lag)


def build_df(raw, fit_end):
    return build_df_lag(raw, fit_end)


def no_doy(df):
    return [c for c in feature_columns(df) if c != 'dayofyear']


def masked(raw, horizon, features=None):
    """Modèle entraîné sur un df aux fermetures masquées ; les lignes de l'horizon (cible réelle pour le
    score) viennent du df ordinaire reçu de `backtest`."""
    keys = ['date', 'store_nbr', 'family']

    def run(df, fit_end):
        lag = lambda raw, fe, min_lag=16: build_df_lag(raw, fe, min_lag, mask=True)
        if horizon:
            h = gbm_by_horizon(raw, lag, features=features)(lag(raw, fit_end), fit_end)
        else:
            h = gbm(features=features)(lag(raw, fit_end), fit_end)
        out = horizon_rows(df, fit_end)
        out['pred_log'] = out[keys].merge(h[keys + ['pred_log']], on=keys, how='left').pred_log.to_numpy()
        return out
    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizon', action='store_true', help='modèles par horizon (gbm_by_horizon)')
    parser.add_argument('--variants', nargs='+')
    args = parser.parse_args()
    raw = load_raw()
    if args.horizon:
        make = lambda **kw: gbm_by_horizon(raw, build_df_lag, **kw)
    else:
        make = gbm
    variants = {
        'avec fermetures (v2)': lambda: make(),
        'sans fermetures (v3)': lambda: make(exclude=anomalous_rows),
        'fermetures masquées': lambda: masked(raw, args.horizon),
        'sans dayofyear': lambda: make(exclude=anomalous_rows, features=no_doy),
        'fermetures masquées, sans dayofyear': lambda: masked(raw, args.horizon, features=no_doy),
    }
    names = args.variants or list(variants)
    models = {n: variants[n]() for n in names}
    scores, preds = backtest(raw, BACKTEST_FIT_ENDS, build_df, models)
    suffix = '_horizon' if args.horizon else ''
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / f'closures_scores{suffix}.csv', index=False)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    preds[['date', 'store_nbr', 'family', 'y', 'pred_log', 'model', 'window', 'unforeseen_closure']].to_pickle(
        PROCESSED / f'closures_preds{suffix}.pkl')
    tab = scores.pivot(index='window', columns='model', values='RMSLE')[names]
    print(tab.round(4).to_string())
    print(tab.mean().round(4).to_string())


if __name__ == '__main__':
    main()
