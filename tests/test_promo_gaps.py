"""Tests de la correction des promotions non enregistrées (src/data.py).

Chaque test fabrique un petit jeu de données artificiel (2 magasins × 2 familles, ~70 jours),
y place un cas précis (trou, vraie fermeture, arrêt long…) et vérifie le comportement attendu.
"""
import numpy as np
import pandas as pd
import pytest

from src.data import build_panel, fix_promo_gaps

START = pd.Timestamp('2016-12-01')
TEST_START = pd.Timestamp('2017-01-25')     # les 16 derniers jours jouent le rôle du test
END = pd.Timestamp('2017-02-09')


def make_data():
    """Ventes stables (100 par famille et par jour), ~30 promotions par famille et par jour.
    Pas de ligne le 25 décembre, comme dans les vraies données."""
    dates = [d for d in pd.date_range(START, END) if not (d.month == 12 and d.day == 25)]
    rows = [dict(date=d, store_nbr=s, family=f, sales=100.0, onpromotion=30 + i % 3)
            for i, d in enumerate(dates) for s in (1, 2) for f in ('A', 'B')]
    df = pd.DataFrame(rows)
    df.insert(0, 'id', range(len(df)))
    train = df[df.date < TEST_START].reset_index(drop=True)
    test = df[df.date >= TEST_START].drop(columns='sales').reset_index(drop=True)
    return train, test


def set_values(frame, store, dates, **values):
    mask = (frame.store_nbr == store) & frame.date.isin(pd.to_datetime(dates))
    for col, v in values.items():
        frame.loc[mask, col] = v


def flagged(panel, store=1):
    """Dates signalées comme trou pour un magasin."""
    return sorted(panel.loc[panel.promo_gap & (panel.store_nbr == store), 'date'].dt.strftime('%Y-%m-%d').unique())


def panel_of(train, test, **kw):
    return build_panel(train, test, start=START, **kw)


def test_un_trou_isole_est_detecte_et_rempli():
    train, test = make_data()
    set_values(train, 1, ['2017-01-15'], onpromotion=0)
    p = panel_of(train, test)
    assert flagged(p) == ['2017-01-15']
    assert flagged(p, store=2) == []
    filled = p.loc[p.promo_gap, 'onpromotion']
    assert ((filled >= 30) & (filled <= 32) & (filled == filled.round())).all()
    # les autres valeurs ne bougent pas
    raw = panel_of(train, test, fix_promo=False)
    assert (p.loc[~p.promo_gap, 'onpromotion'].to_numpy() == raw.loc[~p.promo_gap, 'onpromotion'].to_numpy()).all()


def test_un_trou_de_deux_jours_est_detecte():
    train, test = make_data()
    set_values(train, 1, ['2017-01-15', '2017-01-16'], onpromotion=0)
    assert flagged(panel_of(train, test)) == ['2017-01-15', '2017-01-16']


def test_une_vraie_fermeture_n_est_pas_corrigee():
    train, test = make_data()
    set_values(train, 1, ['2017-01-15'], onpromotion=0, sales=0.0)
    assert flagged(panel_of(train, test)) == []


def test_une_fermeture_au_tout_debut_du_panel_n_est_pas_corrigee():
    # 3e jour du panel : pas encore 7 jours d'historique pour la médiane des jours précédents
    train, test = make_data()
    set_values(train, 1, ['2016-12-03'], onpromotion=0, sales=0.0)
    assert flagged(panel_of(train, test)) == []


def test_un_long_arret_des_promotions_n_est_pas_corrige():
    train, test = make_data()
    stop = pd.date_range('2017-01-10', periods=5)
    set_values(train, 1, stop, onpromotion=0)
    assert flagged(panel_of(train, test)) == []


def test_un_long_arret_coupe_par_un_jour_de_fermeture_n_est_pas_corrige():
    # le 3e jour (ventes effondrées) ne doit pas couper l'arrêt en deux suites courtes
    train, test = make_data()
    set_values(train, 1, pd.date_range('2017-01-10', periods=5), onpromotion=0)
    set_values(train, 1, ['2017-01-12'], sales=0.0)
    assert flagged(panel_of(train, test)) == []


def test_premier_janvier_et_noel_ne_sont_pas_signales():
    train, test = make_data()
    for s in (1, 2):
        set_values(train, s, ['2017-01-01'], onpromotion=0, sales=5.0)
    p = panel_of(train, test)
    assert not p.promo_gap.any()
    # le 25/12 (absent des données) a 0 promotion dans le panel mais n'est pas signalé
    assert (p.loc[p.date == '2016-12-25', 'onpromotion'] == 0).all()


def test_un_trou_dans_la_periode_de_test_est_detecte():
    train, test = make_data()
    set_values(test, 1, ['2017-02-01'], onpromotion=0)
    assert flagged(panel_of(train, test)) == ['2017-02-01']


def test_known_until_rend_la_detection_aveugle_apres_cette_date():
    # vraie fermeture le 21/01 : exclue si ses ventes sont connues, signalée si on fait
    # comme si elles étaient inconnues (known_until = 20/01), comme pour un jour du test
    train, test = make_data()
    set_values(train, 1, ['2017-01-21'], onpromotion=0, sales=0.0)
    assert flagged(panel_of(train, test)) == []
    assert flagged(panel_of(train, test, known_until='2017-01-20')) == ['2017-01-21']


def test_le_resultat_ne_depend_pas_de_l_ordre_des_lignes():
    train, test = make_data()
    set_values(train, 1, ['2017-01-15'], onpromotion=0)
    raw = panel_of(train, test, fix_promo=False)
    expected = fix_promo_gaps(raw)
    shuffled = raw.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(fix_promo_gaps(shuffled), expected)
    by_series = raw.sort_values(['store_nbr', 'family', 'date'])
    pd.testing.assert_frame_equal(fix_promo_gaps(by_series), expected)


def test_un_panel_incomplet_est_refuse():
    train, test = make_data()
    raw = panel_of(train, test, fix_promo=False)
    incomplete = raw[~((raw.store_nbr == 2) & (raw.family == 'B'))]
    with pytest.raises(ValueError, match='incomplet'):
        fix_promo_gaps(incomplete)
