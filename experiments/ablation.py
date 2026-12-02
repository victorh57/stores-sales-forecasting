"""Étude d'ablation : retirer chaque groupe de variables et mesurer l'effet sur les 5 fenêtres de validation.

Lancer depuis la racine du projet (≈ 40 min) :
    .venv\\Scripts\\python experiments\\ablation.py
Résultat : reports/results/ablation_scores.csv (présenté dans notebooks/05_variables.ipynb).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, build_panel                                  # noqa: E402
from src.features import build_features, features_without, FEATURE_GROUPS   # noqa: E402
from src.evaluate import BACKTEST_FIT_ENDS                                  # noqa: E402
from src.model import backtest, gbm                                         # noqa: E402

OUT = ROOT / 'reports' / 'results' / 'ablation_scores.csv'


def build_df(raw, fit_end):
    return build_features(build_panel(raw['train'], raw['test'], known_until=fit_end), raw['stores'], raw['holidays'])


def main():
    raw = load_raw()
    models = {'toutes les variables': gbm(seed=0)}
    for g in FEATURE_GROUPS:
        models[f'sans {g}'] = gbm(seed=0, features=lambda df, g=g: features_without(df, g))
    scores, _ = backtest(raw, BACKTEST_FIT_ENDS, build_df, models)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT, index=False)
    print(f'{OUT} écrit')


if __name__ == '__main__':
    main()
