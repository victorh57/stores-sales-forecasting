"""Nouvelles variables : ajouter chaque groupe expérimental (src.features.EXTRA_GROUPS) au modèle actuel
et mesurer l'effet sur les 5 fenêtres de validation.

Lancer depuis la racine du projet (≈ 25 min) :
    .venv\\Scripts\\python experiments\\extra_features.py
Résultat : reports/results/extras_scores.csv (présenté dans notebooks/05_variables.ipynb).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, build_panel                                            # noqa: E402
from src.features import (build_features, add_extra_features, feature_columns,       # noqa: E402
                          EXTRA_GROUPS, EXTRA_FEATURES)
from src.evaluate import BACKTEST_FIT_ENDS                                            # noqa: E402
from src.model import backtest, gbm                                                   # noqa: E402

OUT = ROOT / 'reports' / 'results' / 'extras_scores.csv'


def build_df(raw, fit_end):
    df = build_features(build_panel(raw['train'], raw['test'], known_until=fit_end), raw['stores'], raw['holidays'])
    return add_extra_features(df, raw)


def current(df):
    return [c for c in feature_columns(df) if c not in EXTRA_FEATURES]


def main():
    raw = load_raw()
    models = {'modèle actuel': gbm(seed=0, features=current)}
    for g, cols in EXTRA_GROUPS.items():
        models[f'+ {g}'] = gbm(seed=0, features=lambda df, cols=cols: current(df) + cols)
    scores, _ = backtest(raw, BACKTEST_FIT_ENDS, build_df, models)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT, index=False)
    print(f'{OUT} écrit')


if __name__ == '__main__':
    main()
