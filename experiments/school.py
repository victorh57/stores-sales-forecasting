"""Rentrée scolaire (notebook 15) : les variables « an dernier » aident-elles SCHOOL AND OFFICE SUPPLIES ?

Le test de l'étude 05 jugeait ces variables sur la moyenne de toutes les familles, ce qui noie un effet qui ne
concerne qu'une famille pendant quelques semaines. On compare ici, au retard 16 et sans les jours de fermeture,
le modèle actuel et le modèle + `ly_level`, `ly_ramp`, sur le score global **et** sur le score de la famille.

Lancer depuis la racine du projet (≈ 10 min) :
    .venv\\Scripts\\python experiments\\school.py
Résultats : reports/results/school_scores.csv (une ligne par modèle × fenêtre × périmètre).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, build_panel                                            # noqa: E402
from src.features import build_features, add_extra_features, feature_columns, EXTRA_FEATURES  # noqa: E402
from src.evaluate import BACKTEST_FIT_ENDS, window_scores                             # noqa: E402
from src.model import backtest, gbm, anomalous_rows                                   # noqa: E402

OUT = ROOT / 'reports' / 'results' / 'school_scores.csv'
FAMILY = 'SCHOOL AND OFFICE SUPPLIES'


def build_df(raw, fit_end):
    df = build_features(build_panel(raw['train'], raw['test'], known_until=fit_end), raw['stores'], raw['holidays'])
    return add_extra_features(df, raw, groups=('an dernier',))


def current(df):
    return [c for c in feature_columns(df) if c not in EXTRA_FEATURES]


def main():
    raw = load_raw()
    models = {
        'modèle actuel': gbm(exclude=anomalous_rows, features=current),
        '+ an dernier': gbm(exclude=anomalous_rows, features=lambda df: current(df) + ['ly_level', 'ly_ramp']),
    }
    _, preds = backtest(raw, BACKTEST_FIT_ENDS, build_df, models)
    rows = []
    for (model, window), h in preds.groupby(['model', 'window']):
        for scope, part in [('toutes familles', h), (FAMILY, h[h.family_name == FAMILY])]:
            rows.append({'model': model, 'window': window, 'scope': scope,
                         **window_scores(part, part.unforeseen_closure.astype(bool))})
    scores = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT, index=False)
    tab = scores.pivot_table(index=['scope', 'window'], columns='model', values='RMSLE')
    print(tab.round(4).to_string())


if __name__ == '__main__':
    main()
