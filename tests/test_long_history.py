"""Tests de l'historique long (notebook 17) : mois morts masqués, promotions inconnues, début d'entraînement."""
import numpy as np
import pandas as pd

from src.data import build_panel, mask_dead_months


def make_data():
    """2 magasins × 2 familles du 01/01 au 31/05/2014, 10 ventes par jour ; test : 01-05/06/2014."""
    dates = pd.date_range('2014-01-01', '2014-06-05')
    rows = [dict(id=i, date=d, store_nbr=s, family=f, sales=10.0, onpromotion=2)
            for i, (d, s, f) in enumerate((d, s, f) for d in dates for s in (1, 2) for f in ('A', 'B'))]
    data = pd.DataFrame(rows)
    test = data[data.date > '2014-05-31'].drop(columns='sales')
    return data[data.date <= '2014-05-31'].copy(), test


def test_un_mois_a_zero_dans_tous_les_magasins_est_masque():
    train, test = make_data()
    train.loc[(train.family == 'A') & (train.date.dt.month == 2), 'sales'] = 0.0      # février mort pour A
    train.loc[(train.family == 'B') & (train.store_nbr == 1) & (train.date.dt.month == 3), 'sales'] = 0.0  # un seul magasin
    p = build_panel(train, test, start='2014-01-01', fix_promo=False, mask_dead=True)
    masked = p[p.sales.isna() & ~p.closed & ~p.is_test]
    assert set(masked.family) == {'A'} and set(masked.date.dt.month) == {2}
    assert len(masked) == 28 * 2
    assert (p.loc[(p.family == 'B') & (p.date.dt.month == 3) & (p.store_nbr == 1), 'sales'] == 0).all()


def test_un_mois_incomplet_apres_known_until_n_est_pas_masque():
    """Un mois à zéro qui n'est pas entièrement connu (fenêtre de validation) n'est pas touché."""
    train, test = make_data()
    train.loc[(train.family == 'A') & (train.date >= '2014-05-01'), 'sales'] = 0.0
    p = build_panel(train, test, start='2014-01-01', fix_promo=False, mask_dead=True, known_until='2014-05-20')
    assert p.loc[(p.family == 'A') & (p.date.dt.month == 5), 'sales'].eq(0).all()


def test_promotions_inconnues_avant_promo_start():
    train, test = make_data()
    p = build_panel(train, test, start='2014-01-01', fix_promo=True, promo_start='2014-04-01')
    assert p.loc[p.date < '2014-04-01', 'onpromotion'].isna().all()
    assert p.loc[p.date >= '2014-04-01', 'onpromotion'].eq(2).all()


def test_options_par_defaut_inchangees():
    """Sans les options, le panel est identique (non-régression de la v4)."""
    train, test = make_data()
    train.loc[train.family == 'A', 'sales'] = 0.0
    a = build_panel(train, test, start='2014-01-01')
    b = build_panel(train, test, start='2014-01-01', mask_dead=False, promo_start=None)
    pd.testing.assert_frame_equal(a, b)
    assert a.loc[~a.is_test & ~a.closed, 'sales'].notna().all()


def test_mask_dead_months_ne_modifie_pas_le_panel_d_origine():
    train, test = make_data()
    train.loc[(train.family == 'A') & (train.date.dt.month == 2), 'sales'] = 0.0
    p = build_panel(train, test, start='2014-01-01', fix_promo=False)
    out = mask_dead_months(p)
    assert out.sales.isna().sum() > p.sales.isna().sum()
    assert p.loc[(p.family == 'A') & (p.date.dt.month == 2), 'sales'].eq(0).all()


def test_train_start():
    from src.model import training_rows, TRAIN_START
    dates = pd.date_range('2015-01-01', '2015-12-31')
    df = pd.DataFrame(dict(date=dates, store_nbr=1, family=0, y=1.0, closed=False, has_sold=True))
    fit_end = pd.Timestamp('2015-12-31')
    assert training_rows(df, fit_end).date.min() == TRAIN_START
    assert training_rows(df, fit_end, train_start='2015-03-01').date.min() == pd.Timestamp('2015-03-01')
    assert np.isclose(len(training_rows(df, fit_end, train_start='2015-03-01')), 306)
