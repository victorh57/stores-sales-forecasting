"""Tests des fenêtres de validation, de la détection des fermetures et de la règle des zéros."""
import numpy as np
import pandas as pd

from src.evaluate import BACKTEST_FIT_ENDS, HORIZON, unforeseen_closures, window_name, window_scores
from src.model import apply_dead_rule, closed_stores

FIT_END = pd.Timestamp('2017-01-31')


def make_df(days_before=30):
    """2 magasins × 2 familles, ventes y = log1p(100) chaque jour, de fit_end − days_before à fit_end + 16."""
    dates = pd.date_range(FIT_END - pd.Timedelta(days=days_before), FIT_END + pd.Timedelta(days=HORIZON))
    df = pd.DataFrame([dict(date=d, store_nbr=s, family=f, y=np.log1p(100.0))
                       for d in dates for s in (1, 2) for f in (0, 1)])
    return df


def set_y(df, store, dates, value=0.0, family=None):
    m = (df.store_nbr == store) & df.date.isin(pd.to_datetime(dates))
    if family is not None:
        m &= df.family == family
    df.loc[m, 'y'] = value


def horizon_of(df):
    return df[(df.date > FIT_END) & (df.date <= FIT_END + pd.Timedelta(days=HORIZON))].copy()


def closed_days(df, store=1):
    h = horizon_of(df)
    mask = unforeseen_closures(df, h, FIT_END)
    return sorted(h.loc[mask & (h.store_nbr == store), 'date'].dt.strftime('%m-%d').unique())


# --- fenêtres -----------------------------------------------------------------------------

def test_les_noms_des_fenetres_correspondent_aux_dates():
    for name, fe in BACKTEST_FIT_ENDS.items():
        assert name == window_name(fe)
        assert name.startswith(f'{fe + pd.Timedelta(days=1):%Y-%m-%d}')
        assert name.endswith(f'{fe + pd.Timedelta(days=HORIZON):%m-%d}')
    assert window_name(pd.Timestamp('2017-07-30')) == '2017-07-31 → 08-15'
    assert len(BACKTEST_FIT_ENDS) == 5


# --- fermetures imprévisibles ---------------------------------------------------------------

def test_une_fermeture_qui_commence_apres_fit_end_est_exclue_jour_par_jour():
    df = make_df()
    set_y(df, 1, pd.date_range('2017-02-05', '2017-02-07'))
    assert closed_days(df) == ['02-05', '02-06', '02-07']
    assert closed_days(df, store=2) == []


def test_une_fermeture_deja_commencee_a_fit_end_reste_dans_le_score():
    # cas du magasin 18 au 15/08/2016 : fermé dès le dernier jour connu, donc prévisible
    df = make_df()
    set_y(df, 1, pd.date_range('2017-01-31', '2017-02-10'))
    assert closed_days(df) == []


def test_un_magasin_dont_une_seule_famille_vend_zero_n_est_pas_ferme():
    df = make_df()
    set_y(df, 1, ['2017-02-05'], family=0)
    assert closed_days(df) == []


def test_window_scores_exclut_seulement_les_jours_fermes():
    df = make_df()
    set_y(df, 1, ['2017-02-05'])
    h = horizon_of(df)
    h['pred_log'] = h.y.where(h.y > 0, np.log1p(100.0))   # prévision parfaite sauf le jour fermé
    mask = unforeseen_closures(df, h, FIT_END)
    s = window_scores(h, mask)
    assert s['RMSLE'] == 0
    assert s['RMSLE toutes lignes'] > 0
    assert s['part exclue'] == mask.mean() == 2 / len(h)   # 2 familles × 1 jour


# --- règle des zéros ------------------------------------------------------------------------

def test_la_regle_des_zeros_ne_touche_pas_une_serie_absente_de_l_historique_recent():
    df = make_df()
    set_y(df, 1, pd.date_range(FIT_END - pd.Timedelta(days=30), FIT_END), family=0)   # série morte
    recent_cut = df[~((df.store_nbr == 2) & (df.family == 1) & (df.date <= FIT_END))]  # série sans historique
    h = horizon_of(recent_cut)
    out = apply_dead_rule(recent_cut, h, np.ones(len(h)), FIT_END)
    by_series = pd.Series(out, index=h.index).groupby([h.store_nbr, h.family]).max()
    assert by_series[(1, 0)] == 0      # morte → 0
    assert by_series[(2, 1)] == 1      # absente de l'historique → prévision du modèle conservée
    assert by_series[(1, 1)] == 1 and by_series[(2, 0)] == 1


# --- règle des magasins fermés ----------------------------------------------------------------

def _apply(df, **kw):
    h = horizon_of(df)
    out = apply_dead_rule(df, h, np.ones(len(h)), FIT_END, **kw)
    return pd.Series(out, index=h.index).groupby(h.store_nbr).max()


def test_un_magasin_ferme_le_dernier_jour_connu_est_prevu_a_zero():
    df = make_df()
    set_y(df, 1, [FIT_END])
    by_store = _apply(df)
    assert by_store[1] == 0 and by_store[2] == 1
    assert closed_stores(df, FIT_END) == {1}


def test_la_regle_des_magasins_fermes_peut_etre_desactivee():
    df = make_df()
    set_y(df, 1, [FIT_END])
    assert _apply(df, closed_store_rule=False)[1] == 1


def test_un_magasin_ferme_la_veille_mais_ouvert_le_dernier_jour_n_est_pas_touche():
    df = make_df()
    set_y(df, 1, [FIT_END - pd.Timedelta(days=1)])
    assert closed_stores(df, FIT_END) == set()
    assert _apply(df)[1] == 1


def test_un_magasin_dont_une_seule_famille_vend_zero_le_dernier_jour_n_est_pas_ferme():
    df = make_df()
    set_y(df, 1, [FIT_END], family=0)
    assert closed_stores(df, FIT_END) == set()


def test_un_magasin_jamais_ouvert_n_est_pas_un_magasin_ferme():
    # relève de la règle des séries mortes, pas de celle-ci
    df = make_df()
    set_y(df, 1, df.date[df.date <= FIT_END].unique())
    assert closed_stores(df, FIT_END) == set()


def test_pas_de_regle_un_premier_janvier():
    jan1 = pd.Timestamp('2017-01-01')
    df = make_df()
    for s in (1, 2):
        set_y(df, s, [jan1])
    assert closed_stores(df, jan1) == set()
