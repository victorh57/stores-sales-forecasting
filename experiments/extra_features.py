r"""Nouvelles variables : ajouter chaque groupe expérimental (src.features.EXTRA_GROUPS) au modèle actuel
et mesurer l'effet sur les 5 fenêtres de validation.

Lancer depuis la racine du projet :
    .venv\Scripts\python experiments\extra_features.py                          # tous les groupes (notebook 05)
    .venv\Scripts\python experiments\extra_features.py --groups niveau --exclude --out extras_niveau_scores.csv
`--exclude` : entraînement sans les jours de fermeture (`anomalous_rows`, standard depuis le notebook 07 ; l'étude
05 a été faite sans). Résultat : reports/results/<out> (par défaut extras_scores.csv, notebook 05).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, build_panel                                            # noqa: E402
from src.features import (build_features, add_extra_features, feature_columns,       # noqa: E402
                          EXTRA_GROUPS, EXTRA_FEATURES)
from src.evaluate import BACKTEST_FIT_ENDS                                            # noqa: E402
from src.model import backtest, gbm, anomalous_rows                                   # noqa: E402

RESULTS = ROOT / 'reports' / 'results'


def current(df):
    return [c for c in feature_columns(df) if c not in EXTRA_FEATURES]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--groups', nargs='+', default=list(EXTRA_GROUPS), choices=list(EXTRA_GROUPS))
    parser.add_argument('--exclude', action='store_true', help='entraînement sans les jours de fermeture')
    parser.add_argument('--out', default='extras_scores.csv')
    args = parser.parse_args()
    raw = load_raw()

    def build_df(raw, fit_end):
        df = build_features(build_panel(raw['train'], raw['test'], known_until=fit_end), raw['stores'],
                            raw['holidays'])
        return add_extra_features(df, raw, groups=tuple(args.groups))

    exclude = anomalous_rows if args.exclude else None
    models = {'modèle actuel': gbm(seed=0, features=current, exclude=exclude)}
    for g in args.groups:
        cols = EXTRA_GROUPS[g]
        models[f'+ {g}'] = gbm(seed=0, features=lambda df, cols=cols: current(df) + cols, exclude=exclude)
    scores, _ = backtest(raw, BACKTEST_FIT_ENDS, build_df, models)
    out = RESULTS / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out, index=False)
    tab = scores.pivot(index='window', columns='model', values='RMSLE')
    print(tab.round(4).to_string())
    print(tab.sub(tab['modèle actuel'], axis=0).mean().round(4).to_string())


if __name__ == '__main__':
    main()
