r"""Fenêtres de fin août supplémentaires (16 → 31/08/2014 et 2015), rendues possibles par le panel long (notebook 19).

La v5 (demi-vie 180 j) et la v6 (historique long, demi-vie 365 j) gagnaient sur les 5 fenêtres de validation et ont
perdu sur Kaggle (fin août 2017). Une seule fenêtre de validation ressemble au test (16 → 31/08/2016) : on en ajoute
deux, pour voir si la pondération des lignes récentes et l'historique ancien aident aussi en fin d'août.

Variantes (retard 16, `exclude=anomalous_rows`, panel long `long_history.long_df_lag`) :
- « 12 derniers mois » : entraînement sur les 365 jours précédant la fin de l'entraînement ;
- « tout l'historique » : dès le 01/06/2013, sans pondération ;
- « tout, demi-vie 365 » (comme la v6) et « tout, demi-vie 180 » (comme la v5).

Score : RMSLE sur les lignes prévisibles (`clean_scores`) : hors fermetures imprévisibles, mois morts et séries sans
vente sur les 28 jours précédents (faux zéros magasin × famille, magasins pas encore ouverts) ; aussi sans PRODUCE.

Lancer depuis la racine du projet :
    .venv\Scripts\python experiments\august_windows.py          (≈ 10 min ; --rescore : scores seuls)
Résultats : reports/results/august_windows_scores.csv, data/processed/august_windows_preds.pkl.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))

from src.data import load_raw                  # noqa: E402
from src.evaluate import window_name, rmse_log                           # noqa: E402
from src.model import backtest, gbm, anomalous_rows                      # noqa: E402
from long_history import long_df_lag, LONG_TRAIN_START                   # noqa: E402

RESULTS = ROOT / 'reports' / 'results'
PROCESSED = ROOT / 'data' / 'processed'
FIT_ENDS = {window_name(fe): fe for fe in [pd.Timestamp('2015-08-15'), pd.Timestamp('2014-08-15')]}
LONG = dict(train_start=LONG_TRAIN_START)
VARIANTS = {
    '12 derniers mois': dict(LONG, train_days=365),
    "tout l'historique": dict(LONG),
    'tout, demi-vie 365': dict(LONG, half_life=365),
    'tout, demi-vie 180': dict(LONG, half_life=180),
}


def dead_family_months(raw):
    """(mois, famille) sans aucune vente dans aucun magasin, sur les données complètes."""
    tr = raw['train']
    month = tr.date.dt.to_period('M')
    tot = tr.groupby([month, tr.family]).sales.sum()
    return set(tot.index[tot.eq(0).to_numpy()])


def clean_scores(preds, raw):
    """RMSLE sur les lignes prévisibles : hors fermetures imprévisibles, hors mois morts d'une famille, hors séries
    sans vente sur les 28 jours avant la fenêtre (faux zéros magasin × famille de 2013-2015, surtout PRODUCE, et
    magasins pas encore ouverts : 42 le 21/08/2015, 21 le 24/07/2015, 53 le 29/05/2014). Aussi sans PRODUCE."""
    tr = raw['train']
    dead = list(dead_family_months(raw))
    fam = np.array(sorted(tr.family.unique()))[preds.family]   # `family` est un code dans les variables
    rows = []
    for w, g in preds.assign(fam=fam).groupby('window'):
        fe = g.date.min() - pd.Timedelta(days=1)
        rec = tr[(tr.date > fe - pd.Timedelta(days=28)) & (tr.date <= fe)].groupby(['store_nbr', 'family']).sales.sum()
        alive = pd.MultiIndex.from_arrays([g.store_nbr, g.fam]).isin(rec.index[rec > 0])
        is_dead = pd.MultiIndex.from_arrays([g.date.dt.to_period('M'), g.fam]).isin(dead)
        ok = alive & ~is_dead & ~g.unforeseen_closure.to_numpy()
        for m, k in g[ok].groupby('model'):
            k2 = k[k.fam != 'PRODUCE']
            rows.append({'model': m, 'window': w, 'RMSLE': rmse_log(k.y, k.pred_log),
                         'RMSLE sans PRODUCE': rmse_log(k2.y, k2.pred_log), 'part exclue': 1 - ok.mean()})
    return pd.DataFrame(rows)


def main():
    raw = load_raw()
    models = {name: gbm(exclude=anomalous_rows, **kw) for name, kw in VARIANTS.items()}
    path = PROCESSED / 'august_windows_preds.pkl'
    if '--rescore' in sys.argv:     # recalculer les scores sans réentraîner
        preds = pd.read_pickle(path)
    else:
        _, preds = backtest(raw, FIT_ENDS, long_df_lag, models)
        PROCESSED.mkdir(parents=True, exist_ok=True)
        preds[['date', 'store_nbr', 'family', 'y', 'pred_log', 'model', 'window', 'unforeseen_closure']].to_pickle(path)
    scores = clean_scores(preds, raw)
    scores.to_csv(RESULTS / 'august_windows_scores.csv', index=False)
    tab = scores.pivot(index='window', columns='model', values='RMSLE')[list(VARIANTS)]
    print(tab.round(4).to_string())
    print(scores.pivot(index='window', columns='model', values='RMSLE sans PRODUCE')[list(VARIANTS)].round(4).to_string())
    print(scores.groupby('window')['part exclue'].first().round(3).to_string())


if __name__ == '__main__':
    main()
