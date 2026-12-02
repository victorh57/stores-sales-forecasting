"""Nettoyage de l'entraînement : retirer les jours anormaux (fermetures de magasins, séisme d'avril 2016)
et mesurer l'effet sur les 5 fenêtres de validation, avec le modèle à retard 16.

Lancer depuis la racine du projet :
    .venv\\Scripts\\python experiments\\cleaning.py                  # 5 variantes, graine 0 (≈ 25 min)
    .venv\\Scripts\\python experiments\\cleaning.py --seed 1 --variants "modèle actuel" "sans fermetures" \\
        "sans fermetures + 56 j, sans séisme"                         # contrôle du bruit (≈ 15 min)
    .venv\\Scripts\\python experiments\\cleaning.py --horizon --variants "modèle actuel" "sans fermetures"
                                                                      # modèles par horizon (≈ 50 min)
Résultats : reports/results/cleaning_scores[_seed1][_horizon].csv (présentés dans notebooks/07_nettoyage.ipynb).
"""
import argparse
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, build_panel                      # noqa: E402
from src.features import build_features                         # noqa: E402
from src.evaluate import BACKTEST_FIT_ENDS                      # noqa: E402
from src.model import backtest, gbm, gbm_by_horizon, anomalous_rows, EARTHQUAKE  # noqa: E402

RESULTS = ROOT / 'reports' / 'results'

VARIANTS = {
    'modèle actuel': None,
    'sans fermetures': partial(anomalous_rows, closures=True),
    'sans fermetures + 56 j après': partial(anomalous_rows, closures=True, after_reopen=56),
    'sans séisme': partial(anomalous_rows, closures=False, periods=[EARTHQUAKE]),
    'sans fermetures + 56 j, sans séisme': partial(anomalous_rows, closures=True, after_reopen=56,
                                                   periods=[EARTHQUAKE]),
}


def build_df_lag(raw, fit_end, min_lag=16):
    panel = build_panel(raw['train'], raw['test'], known_until=fit_end)
    return build_features(panel, raw['stores'], raw['holidays'], min_lag=min_lag)


def build_df(raw, fit_end):
    return build_df_lag(raw, fit_end)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--horizon', action='store_true', help='modèles par horizon (gbm_by_horizon)')
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()
    raw = load_raw()
    if args.horizon:
        models = {n: gbm_by_horizon(raw, build_df_lag, seed=args.seed, exclude=VARIANTS[n]) for n in args.variants}
    else:
        models = {n: gbm(seed=args.seed, exclude=VARIANTS[n]) for n in args.variants}
    scores, _ = backtest(raw, BACKTEST_FIT_ENDS, build_df, models)
    suffix = (f'_seed{args.seed}' if args.seed else '') + ('_horizon' if args.horizon else '')
    out = RESULTS / f'cleaning_scores{suffix}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out, index=False)
    print(f'{out} écrit')
    tab = scores.pivot(index='window', columns='model', values='RMSLE')[args.variants]
    print(tab.round(4).to_string())
    print((tab.sub(tab['modèle actuel'], axis=0)).mean().round(4).to_string())


if __name__ == '__main__':
    main()
