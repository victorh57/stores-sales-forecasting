"""Ensembles et cible relative (étapes 1 et 2 du plan, notebook 11).

Chaque membre est évalué sur les 5 fenêtres de validation (entraînement sans les jours de fermeture) et ses
prévisions sont gardées : les mélanges (moyennes de prévisions en log) se calculent ensuite sans réentraîner,
avec `blend_scores`.

Membres :
- « réf gK » : modèle actuel, graine K (la graine ne change que l'échantillon qui fixe les seuils des variables) ;
- « mf 0,5 gK » : `max_features=0.5` (chaque nœud ne voit que la moitié des variables), graine K ;
- « relatif mean_14 » / « relatif dow_mean_8w » : cible relative `y − offset` (cf. `fit(offset=...)`) ;
- « poisson » : perte de Poisson sur les ventes brutes (`fit(target='poisson')`, notebook 16) ;
- « sans id » : modèle sans `store_nbr` ni `family` (apprend par les variables de ventes et la description du magasin).

Lancer depuis la racine du projet :
    .venv\\Scripts\\python experiments\\ensembles.py                   # retard 16 (≈ 35 min)
    .venv\\Scripts\\python experiments\\ensembles.py --horizon --members "réf g0" "..."
    .venv\\Scripts\\python experiments\\ensembles.py --horizon --half-life 180 --members ...   # pondération récente
    .venv\\Scripts\\python experiments\\ensembles.py --members poisson "sans id" --tag diversite   # fichiers à part
Résultats : reports/results/ensembles_scores[_horizon].csv et data/processed/ensembles_preds[_horizon].pkl.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw, build_panel                      # noqa: E402
from src.features import build_features, features_without       # noqa: E402
from src.evaluate import BACKTEST_FIT_ENDS, window_scores       # noqa: E402
from src.model import backtest, gbm, gbm_by_horizon, anomalous_rows  # noqa: E402

RESULTS = ROOT / 'reports' / 'results'
PROCESSED = ROOT / 'data' / 'processed'
MF = {'max_features': 0.5}

MEMBERS = {
    'réf g0': dict(seed=0),
    'réf g1': dict(seed=1),
    'réf g2': dict(seed=2),
    'mf 0,5 g0': dict(seed=0, params=MF),
    'mf 0,5 g1': dict(seed=1, params=MF),
    'mf 0,5 g2': dict(seed=2, params=MF),
    'relatif mean_14': dict(seed=0, offset='mean_14'),
    'relatif dow_mean_8w': dict(seed=0, offset='dow_mean_8w'),
    'poisson': dict(seed=0, target='poisson'),
    'sans id': dict(seed=0, features=lambda df: features_without(df, 'identifiants')),
}
V4 = ['réf g0', 'mf 0,5 g0', 'relatif mean_14', 'relatif dow_mean_8w']   # membres du mélange v4


def build_df_lag(raw, fit_end, min_lag=16):
    panel = build_panel(raw['train'], raw['test'], known_until=fit_end)
    return build_features(panel, raw['stores'], raw['holidays'], min_lag=min_lag)


def build_df(raw, fit_end):
    return build_df_lag(raw, fit_end)


def blend_scores(preds, blends):
    """Scores des mélanges : `blends` = {nom: [membres]} ou {nom: {membre: poids}} ; moyenne des prévisions
    en log1p, par fenêtre. Renvoie un DataFrame (model, window, RMSLE, ...)."""
    keys = ['window', 'date', 'store_nbr', 'family']
    wide = preds.pivot_table(index=keys, columns='model', values='pred_log')
    info = preds.drop_duplicates(keys).set_index(keys)[['y', 'unforeseen_closure']].reindex(wide.index)
    rows = []
    for name, members in blends.items():
        w = members if isinstance(members, dict) else {m: 1.0 for m in members}
        pred = sum(wide[m] * p for m, p in w.items()) / sum(w.values())
        for window, idx in info.groupby(level='window').groups.items():
            h = pd.DataFrame({'y': info.loc[idx, 'y'], 'pred_log': pred.loc[idx]})
            rows.append({'model': name, 'window': window,
                         **window_scores(h, info.loc[idx, 'unforeseen_closure'].astype(bool))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizon', action='store_true', help='modèles par horizon (gbm_by_horizon)')
    parser.add_argument('--members', nargs='+', default=list(MEMBERS), choices=list(MEMBERS))
    parser.add_argument('--half-life', type=float, default=None, help='pondération des lignes récentes (jours)')
    parser.add_argument('--tag', default='', help='suffixe des fichiers de sortie (pour ne pas écraser les autres)')
    args = parser.parse_args()
    raw = load_raw()
    extra = {} if args.half_life is None else {'half_life': args.half_life}
    if args.horizon:
        models = {n: gbm_by_horizon(raw, build_df_lag, exclude=anomalous_rows, **MEMBERS[n], **extra)
                  for n in args.members}
    else:
        models = {n: gbm(exclude=anomalous_rows, **MEMBERS[n], **extra) for n in args.members}
    scores, preds = backtest(raw, BACKTEST_FIT_ENDS, build_df, models)
    suffix = ((f'_{args.tag}' if args.tag else '') + (f'_hl{args.half_life:g}' if args.half_life else '')
              + ('_horizon' if args.horizon else ''))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    preds[['date', 'store_nbr', 'family', 'y', 'pred_log', 'model', 'window', 'unforeseen_closure']].to_pickle(
        PROCESSED / f'ensembles_preds{suffix}.pkl')
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / f'ensembles_scores{suffix}.csv', index=False)
    tab = scores.pivot(index='window', columns='model', values='RMSLE')[args.members]
    print(tab.round(4).to_string())
    print(tab.mean().round(4).to_string())


if __name__ == '__main__':
    main()
