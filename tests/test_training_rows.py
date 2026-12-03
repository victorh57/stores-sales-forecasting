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


def test_masque_des_ventes_des_jours_de_fermeture():
    from src.model import mask_closure_sales
    df = make_df()
    close(df, 1, '2017-01-10', '2017-01-12')
    close(df, 2, '2017-02-05', '2017-02-06')          # après known_until : jour de validation, non masqué
    panel = df.assign(sales=np.expm1(df.y)).drop(columns='y')
    out = mask_closure_sales(panel, FIT_END)
    masked = out.sales.isna() & ~out.closed
    assert sorted(out.loc[masked].date.dt.strftime('%m-%d').unique()) == ['01-10', '01-11', '01-12']
    assert (out.loc[masked].store_nbr == 1).all() and masked.sum() == 3 * 2
    assert (out.loc[out.store_nbr == 2, 'sales'].fillna(-1) == panel.loc[panel.store_nbr == 2, 'sales'].fillna(-1)).all()
    assert panel.sales.loc[masked].eq(0).all()        # le panel d'origine n'est pas modifié


def test_cible_relative_offset():
    """Avec offset, le modèle apprend y − offset et predict rajoute l'offset : une cible égale à l'offset
    est prévue exactement, quel que soit son niveau."""
    from src.model import fit, predict
    df = make_df()
    rng = np.random.default_rng(0)
    level = {(s, f): rng.uniform(1, 6) for s in (1, 2) for f in (0, 1)}
    df['lvl'] = [level[(s, f)] for s, f in zip(df.store_nbr, df.family)]
    df['y'] = np.where(df.closed, np.nan, df.lvl)
    df['x'] = 0.0
    model = fit(df, FIT_END, features=['x'], params={'max_iter': 5, 'min_samples_leaf': 1}, offset='lvl')
    h = predict(model, df.assign(has_sold=True), FIT_END, closed_store_rule=False)
    assert np.allclose(h.pred_log, h.lvl, atol=1e-6)


def test_train_days_et_half_life():
    """train_days restreint l'entraînement aux derniers jours ; half_life donne plus de poids aux jours récents :
    avec une cible qui vaut 1 sur les vieux jours et 3 sur les récents, la prévision se rapproche de 3."""
    from src.model import fit
    df = make_df()
    df['x'] = 0.0
    recent = df.date > FIT_END - pd.Timedelta(days=10)
    df['y'] = np.where(df.closed, np.nan, np.where(recent, 3.0, 1.0))
    p = dict(max_iter=50, min_samples_leaf=1, learning_rate=0.5, l2_regularization=0.0)
    pred = lambda **kw: fit(df, FIT_END, features=['x'], params=p, **kw).predict(df[['x']].iloc[:1])[0]
    assert np.isclose(pred(train_days=10), 3.0, atol=1e-3)
    flat, weighted = pred(), pred(half_life=3)
    assert flat < 2.0 < weighted < 3.0


def test_cible_poisson():
    """Avec target='poisson', le modèle apprend les ventes brutes (perte de Poisson) et predict renvoie log1p
    de la prévision : une série constante à 100 ventes est prévue à log1p(100). Avec offset : refus."""
    import pytest
    from src.model import fit, predict
    df = make_df().assign(x=0.0)
    model = fit(df, FIT_END, features=['x'], params={'max_iter': 50, 'min_samples_leaf': 1}, target='poisson')
    assert model.loss == 'poisson'
    h = predict(model, df, FIT_END, closed_store_rule=False)
    assert np.allclose(h.pred_log, np.log1p(100.0), atol=1e-3)
    with pytest.raises(ValueError):
        fit(df, FIT_END, features=['x'], target='poisson', offset='x')
