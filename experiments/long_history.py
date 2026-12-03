r"""Historique long (notebook 17) : utiliser les données de 2013 à mai 2015, écartées jusqu'ici à cause des faux zéros.

Panel long : départ le 01/01/2013 (`LONG_START`), ventes des mois morts d'une famille mises à NaN (`mask_dead`),
promotions inconnues avant le 01/04/2014 (`promo_start`). Variantes, sans les jours de fermeture :
- « référence » : panel actuel (départ 2015-06-01), entraînement dès le 15/08/2015 ;
- « long, entr. 2015-08 » : panel long, même entraînement (seules les variables changent : `lag_364`, moyennes
  longues… deviennent disponibles dès 2015-08) ;
- « long, entr. 2013-06 » : panel long, entraînement dès le 01/06/2013 ;
- « long, entr. 2013-06, demi-vie 365 » : idem, lignes anciennes pondérées (`half_life=365`).

Lancer depuis la racine du projet :
    .venv\Scripts\python experiments\long_history.py                       # retard 16 (≈ 30 min)
    .venv\Scripts\python experiments\long_history.py --horizon --variants "long, entr. 2013-06"   # 4 membres v4
Résultats : reports/results/long_history_scores[_horizon].csv, data/processed/long_history_preds[_horizon].pkl.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))

from src.data import load_raw, build_panel, LONG_START, PROMO_START   # noqa: E402
from src.features import build_features                               # noqa: E402
from src.evaluate import BACKTEST_FIT_ENDS                            # noqa: E402
from src.model import backtest, gbm, gbm_by_horizon, anomalous_rows   # noqa: E402
from ensembles import MEMBERS, V4, build_df_lag as short_df_lag       # noqa: E402

RESULTS = ROOT / 'reports' / 'results'
PROCESSED = ROOT / 'data' / 'processed'
LONG_TRAIN_START = pd.Timestamp('2013-06-01')   # 5 mois de recul pour les moyennes glissantes (jusqu'à 112 j)


def long_df_lag(raw, fit_end, min_lag=16):
    panel = build_panel(raw['train'], raw['test'], start=LONG_START, known_until=fit_end, mask_dead=True,
                        promo_start=PROMO_START)
    return build_features(panel, raw['stores'], raw['holidays'], min_lag=min_lag)


VARIANTS = {
    'référence': (short_df_lag, {}),
    'long, entr. 2015-08': (long_df_lag, {}),
    'long, entr. 2013-06': (long_df_lag, {'train_start': LONG_TRAIN_START}),
    'long, entr. 2013-06, demi-vie 365': (long_df_lag, {'train_start': LONG_TRAIN_START, 'half_life': 365}),
}


def on_panel(builder, **gbm_kw):
    """Modèle à retard 16 qui construit son propre panel (le df reçu de `backtest` est ignoré)."""
    model = gbm(exclude=anomalous_rows, **gbm_kw)
    return lambda df, fit_end: model(builder(raw_data, fit_end), fit_end)


def main():
    global raw_data
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizon', action='store_true', help='les 4 membres v4 par horizon')
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()
    raw_data = load_raw()
    models = {}
    for v in args.variants:
        builder, kw = VARIANTS[v]
        if args.horizon:
            for m in V4:
                models[f'{v} · {m}'] = gbm_by_horizon(raw_data, builder, exclude=anomalous_rows, **MEMBERS[m], **kw)
        else:
            models[v] = on_panel(builder, **kw)
    # le df de backtest ne sert qu'à définir l'horizon et les fermetures imprévisibles (panel actuel)
    scores, preds = backtest(raw_data, BACKTEST_FIT_ENDS, lambda raw, fe: short_df_lag(raw, fe), models)
    suffix = '_horizon' if args.horizon else ''
    PROCESSED.mkdir(parents=True, exist_ok=True)
    preds[['date', 'store_nbr', 'family', 'y', 'pred_log', 'model', 'window', 'unforeseen_closure']].to_pickle(
        PROCESSED / f'long_history_preds{suffix}.pkl')
    scores.to_csv(RESULTS / f'long_history_scores{suffix}.csv', index=False)
    tab = scores.pivot(index='window', columns='model', values='RMSLE')[list(models)]
    print(tab.round(4).to_string())
    print(tab.mean().round(4).to_string())


if __name__ == '__main__':
    main()
