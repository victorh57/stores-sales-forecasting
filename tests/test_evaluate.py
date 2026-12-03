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


# --- absence de fuite : variables à retard minimum variable ------------------------------------

def test_les_variables_ne_lisent_pas_les_ventes_posterieures_au_retard_minimum():
    """Pour un retard minimum m, les variables des jours ≤ cutoff + m ne changent pas si l'on modifie
    les ventes après le cutoff : c'est ce qui permet au modèle du groupe de jours (…, m) de prévoir
    ces jours sans connaître leurs ventes."""
    from src.data import build_panel
    from src.features import add_extra_features, build_features, feature_columns
    dates = pd.date_range('2016-10-01', '2017-03-31')
    rng = np.random.default_rng(0)
    rows = [dict(id=i, date=d, store_nbr=s, family=f, sales=float(rng.integers(0, 200)), onpromotion=int(rng.integers(0, 5)))
            for i, (d, s, f) in enumerate((d, s, f) for d in dates for s in (1, 2) for f in ('A', 'B'))]
    data = pd.DataFrame(rows)
    stores = pd.DataFrame(dict(store_nbr=[1, 2], city=['X', 'Y'], state=['P', 'Q'], type=['A', 'B'], cluster=[1, 2]))
    holidays = pd.DataFrame(dict(date=pd.to_datetime(['2017-01-01']), type=['Holiday'], locale=['National'],
                                 locale_name=['Ecuador'], description=['Nuevo año'], transferred=[False]))
    cutoff = pd.Timestamp('2017-02-15')
    for m in (4, 16):
        def feats(sales_after_cutoff):
            d = data.copy()
            d.loc[d.date > cutoff, 'sales'] = sales_after_cutoff
            train, test = d[d.date <= '2017-03-15'], d[d.date > '2017-03-15'].drop(columns='sales')
            df = build_features(build_panel(train, test, start=dates[0], fix_promo=False), stores, holidays, min_lag=m)
            df = add_extra_features(df, None, groups=('niveau', 'agrégats'), min_lag=m)
            keep = df.date <= cutoff + pd.Timedelta(days=m)
            return df.loc[keep, feature_columns(df)].reset_index(drop=True)
        pd.testing.assert_frame_equal(feats(0.0), feats(9999.0))


def test_un_retard_minimum_inferieur_a_1_est_refuse():
    import pytest
    from src.features import lag_set
    with pytest.raises(ValueError):
        lag_set(0)


def test_sans_retards_retire_toutes_les_colonnes_lag_quel_que_soit_le_retard_minimum():
    from src.features import features_without
    df = pd.DataFrame(columns=['date', 'y', 'lag_4', 'lag_5', 'lag_364', 'mean_7', 'promo'])
    assert features_without(df, 'retards') == ['mean_7', 'promo']
