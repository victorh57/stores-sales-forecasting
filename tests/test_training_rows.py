"""Tests de l'exclusion des jours anormaux de l'entraînement (src/model.py)."""
import numpy as np
import pandas as pd

from src.model import EARTHQUAKE, anomalous_rows, store_closure_days, training_rows

START = pd.Timestamp('2016-12-20')
FIT_END = pd.Timestamp('2017-01-31')


def make_df():
    """2 magasins × 2 familles, y = log1p(100) chaque jour de START à FIT_END + 16, colonnes de training_rows."""
    dates = pd.date_range(START, FIT_END + pd.Timedelta(days=16))
    df = pd.DataFrame([dict(date=d, store_nbr=s, family=f, y=np.log1p(100.0))
                       for d in dates for s in (1, 2) for f in (0, 1)])
    df['closed'] = (df.date.dt.month == 12) & (df.date.dt.day == 25)
    df.loc[df.closed, 'y'] = np.nan
    df['has_sold'] = True
    return df


def close(df, store, start, end, family=None):
    m = (df.store_nbr == store) & df.date.between(pd.Timestamp(start), pd.Timestamp(end))
    if family is not None:
        m &= df.family == family
    df.loc[m, 'y'] = 0.0


def closure_dates(df, store=1, fit_end=FIT_END):
    days = store_closure_days(df, fit_end)
    return sorted(days.loc[days.store_nbr == store, 'date'].dt.strftime('%m-%d'))


def test_fermeture_detectee_sur_toutes_les_familles():
    df = make_df()
    close(df, 1, '2017-01-10', '2017-01-12')
    assert closure_dates(df) == ['01-10', '01-11', '01-12']
    assert closure_dates(df, store=2) == []


def test_une_seule_famille_a_zero_nest_pas_une_fermeture():
    df = make_df()
    close(df, 1, '2017-01-10', '2017-01-12', family=0)
    assert closure_dates(df) == []


def test_premier_janvier_et_avant_ouverture_ne_sont_pas_des_fermetures():
    df = make_df()
    close(df, 1, '2016-12-20', '2016-12-22')      # magasin pas encore ouvert
    close(df, 2, '2017-01-01', '2017-01-01')      # fermeture normale du 1er janvier
    assert closure_dates(df, store=1) == []
    assert closure_dates(df, store=2) == []


def test_fermeture_apres_fit_end_ignoree():
    """Les jours postérieurs à fit_end (horizon) ne servent pas à détecter les fermetures."""
    df = make_df()
    close(df, 1, '2017-02-02', '2017-02-05')
    assert closure_dates(df) == []


def test_jours_apres_reouverture_exclus():
    df = make_df()
    close(df, 1, '2017-01-10', '2017-01-11')
    mask = anomalous_rows(df, FIT_END, after_reopen=3)
    dates = sorted(df.loc[mask & (df.store_nbr == 1), 'date'].dt.strftime('%m-%d').unique())
    assert dates == ['01-10', '01-11', '01-12', '01-13', '01-14']
    assert not mask[df.store_nbr == 2].any()


def test_periode_exclue_pour_tous_les_magasins():
    df = make_df()
    mask = anomalous_rows(df, FIT_END, closures=False,
                          periods=[(pd.Timestamp('2017-01-05'), pd.Timestamp('2017-01-06'))])
    assert mask.sum() == 2 * 4           # 2 jours × 2 magasins × 2 familles
    assert set(df.loc[mask, 'date'].dt.day) == {5, 6}


def test_training_rows_retire_les_lignes_exclues():
    df = make_df()
    close(df, 1, '2017-01-10', '2017-01-11')
    base = training_rows(df, FIT_END)
    cleaned = training_rows(df, FIT_END, exclude=anomalous_rows)
    assert len(base) - len(cleaned) == 2 * 2           # 2 jours × 2 familles du magasin 1
    assert (cleaned.date <= FIT_END).all()
    assert len(training_rows(df, FIT_END, exclude=None)) == len(base)


def test_periode_du_seisme():
    assert EARTHQUAKE == (pd.Timestamp('2016-04-16'), pd.Timestamp('2016-05-15'))


def test_params_remplace_les_hyperparametres_sans_modifier_PARAMS():
    from src.model import PARAMS, fit
    before = dict(PARAMS)
    df = make_df().assign(x=lambda d: d.store_nbr.astype(float), sales=0.0, onpromotion=0.0, is_test=False,
                          id=0, family_name='A')
    model = fit(df, FIT_END, features=['x'], params={'max_iter': 5, 'learning_rate': 0.2})
    assert (model.max_iter, model.learning_rate) == (5, 0.2)
    assert model.max_leaf_nodes == PARAMS['max_leaf_nodes']
    assert PARAMS == before
