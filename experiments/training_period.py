"""Période d'entraînement et pondération des données récentes (étape 1 du plan, notebook 13).

Variantes du modèle actuel (entraînement sans les jours de fermeture), sur les 5 fenêtres de validation :
- « référence » : tout l'historique depuis `TRAIN_START` (15/08/2015), environ 2 ans pour les fenêtres de 2017 ;
- « 365 j » / « 540 j » : seulement les N derniers jours avant la fin de l'entraînement (`train_days`) ;
- « demi-vie N j » : toutes les lignes, pondérées par 0,5 ** (âge / N) (`half_life`).
Pour la fenêtre 16 → 31/08/2016, l'historique ne fait qu'un an : « 365 j » et « 540 j » y valent la référence.

Lancer depuis la racine du projet :
    .venv\\Scripts\\python experiments\\training_period.py                  # retard 16 (≈ 30 min)
    .venv\\Scripts\\python experiments\\training_period.py --horizon --variants "référence" "..."
Résultats : reports/results/training_period_scores[_horizon].csv et
data/processed/training_period_preds[_horizon].pkl.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, build_panel                      # noqa: E402
from src.features import build_features                         # noqa: E402
from src.evaluate import BACKTEST_FIT_ENDS                      # noqa: E402
from src.model import backtest, gbm, gbm_by_horizon, anomalous_rows  # noqa: E402

RESULTS = ROOT / 'reports' / 'results'
PROCESSED = ROOT / 'data' / 'processed'

VARIANTS = {
    'référence': {},
    '365 j': {'train_days': 365},
    '540 j': {'train_days': 540},
    'demi-vie 365 j': {'half_life': 365},
    'demi-vie 180 j': {'half_life': 180},
    'demi-vie 90 j': {'half_life': 90},
}


def build_df_lag(raw, fit_end, min_lag=16):
    panel = build_panel(raw['train'], raw['test'], known_until=fit_end)
    return build_features(panel, raw['stores'], raw['holidays'], min_lag=min_lag)


def build_df(raw, fit_end):
    return build_df_lag(raw, fit_end)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizon', action='store_true', help='modèles par horizon (gbm_by_horizon)')
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument('--offset', default=None, help="cible relative (ex. 'mean_14')")
    args = parser.parse_args()
    raw = load_raw()
    if args.horizon:
        models = {n: gbm_by_horizon(raw, build_df_lag, exclude=anomalous_rows, offset=args.offset, **VARIANTS[n])
                  for n in args.variants}
    else:
        models = {n: gbm(exclude=anomalous_rows, offset=args.offset, **VARIANTS[n]) for n in args.variants}
    scores, preds = backtest(raw, BACKTEST_FIT_ENDS, build_df, models)
    suffix = (f'_{args.offset}' if args.offset else '') + ('_horizon' if args.horizon else '')
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / f'training_period_scores{suffix}.csv', index=False)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    preds[['date', 'store_nbr', 'family', 'y', 'pred_log', 'model', 'window', 'unforeseen_closure']].to_pickle(
        PROCESSED / f'training_period_preds{suffix}.pkl')
    tab = scores.pivot(index='window', columns='model', values='RMSLE')[args.variants]
    print(tab.round(4).to_string())
    print(tab.sub(tab['référence'], axis=0).mean().round(4).to_string())


if __name__ == '__main__':
    main()
