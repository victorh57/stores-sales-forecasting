"""Soumission de diagnostic (notebook 15) : la v4, avec SCHOOL AND OFFICE SUPPLIES relevée dans la Sierra en fin août.

Aucune correction de la rentrée ne passe la validation (notebook 15), mais les données suggèrent que la v4
sous-estime la fin août 2017 dans les magasins de la Sierra (pic attendu vers le 31/08). Ce fichier sert seulement
à **mesurer** cet enjeu sur Kaggle : il n'est pas un candidat au modèle final.

Recalage : projection additive du niveau moyen de la Sierra (courbe 2016 décalée, ajustée sur les 21 derniers jours
connus, cf. notebook 15, partie 5) ; quand elle dépasse le niveau moyen prévu par la v4 (moyenne glissante 7 j),
l'écart est ajouté en log aux prévisions de chaque magasin du groupe. Les autres lignes ne changent pas.

Lancer depuis la racine du projet (quelques secondes, à partir du fichier v4 du notebook 12) :
    .venv\\Scripts\\python experiments\\submission_rentree.py
Résultat : submissions/submission_diag_rentree.csv (non soumis).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_raw   # noqa: E402

FAMILY = 'SCHOOL AND OFFICE SUPPLIES'
FIT_END = pd.Timestamp('2017-08-15')
V4 = ROOT / 'submissions' / 'submission_v4_melange.csv'
OUT = ROOT / 'submissions' / 'submission_diag_rentree.csv'


def season_stores(Y, fit_end, months=(8, 9)):
    """Magasins dont la famille a son pic mensuel en août-septembre sur les 365 jours ≤ fit_end (Sierra)."""
    past = Y.loc[fit_end - pd.Timedelta(days=364):fit_end]
    peak = past.groupby(past.index.month).mean().idxmax()
    return list(peak.index[peak.isin(months)])


def additive_projection(Y, stores, fit_end, fit_days=21, shifts=range(-14, 22)):
    """Niveau moyen projeté du groupe sur les 16 jours suivants : a + courbe de l'an dernier avancée de s jours."""
    G = Y.loc[:fit_end, stores].mean(axis=1)
    past, centred = G.rolling(7, min_periods=4).mean(), G.rolling(7, center=True, min_periods=4).mean()
    days = pd.date_range(fit_end - pd.Timedelta(days=fit_days - 1), fit_end)
    best = None
    for s in shifts:
        x = past.reindex(days - pd.Timedelta(days=364 - s)).to_numpy()
        y = past.reindex(days).to_numpy()
        a = np.mean(y - x)
        e = np.sqrt(np.mean((y - x - a) ** 2))
        if best is None or e < best[0]:
            best = (e, s, a)
    e, s, a = best
    h = pd.date_range(fit_end + pd.Timedelta(days=1), periods=16)
    print(f'projection : avance {s} j, a = {a:+.2f}, erreur d\'ajustement {e:.3f}')
    return pd.Series(a + centred.reindex(h - pd.Timedelta(days=364 - s)).to_numpy(), index=h)


def main():
    raw = load_raw()
    tr = raw['train'][(raw['train'].family == FAMILY) & (raw['train'].date >= '2015-06-01')]
    Y = tr.assign(y=np.log1p(tr.sales)).pivot(index='date', columns='store_nbr', values='y')
    stores = season_stores(Y, FIT_END)
    proj = additive_projection(Y, stores, FIT_END)

    sub = pd.read_csv(V4)
    test = raw['test'].merge(sub, on='id', validate='one_to_one').assign(pred=lambda d: np.log1p(d.sales))
    rows = (test.family == FAMILY) & test.store_nbr.isin(stores)
    M = test[rows].groupby('date').pred.mean().rolling(7, center=True, min_periods=4).mean()
    adj = (proj - M).clip(lower=0)
    test.loc[rows, 'pred'] += adj.reindex(test.loc[rows, 'date']).to_numpy()
    out = test[['id']].assign(sales=np.expm1(test.pred))
    assert len(out) == len(sub) and out.sales.notna().all()

    print(f'{len(stores)} magasins, {rows.sum()} lignes ; recalage moyen par jour (log) :')
    print(pd.DataFrame({'v4 (moy. 7 j)': M, 'projection': proj, 'ajout': adj}).round(2).to_string())
    changed = (out.sales - sub.sales).abs() > 1e-9
    print(f'lignes modifiées : {changed.sum()} sur {len(out)}')
    out.to_csv(OUT, index=False)
    print(f'{OUT} écrit (non soumis)')


if __name__ == '__main__':
    main()
