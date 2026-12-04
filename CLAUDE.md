# CLAUDE.md — Store Sales Forecasting (Kaggle)

Compétition Kaggle `store-sales-time-series-forecasting` : prévoir `sales` par jour pour 54 magasins × 33 familles
(1 782 séries) sur 16 jours (16 → 31/08/2017). Métrique : RMSLE. Dépôt : `victorh57/stores-sales-forecasting`.

## Règles du projet (à respecter impérativement)

- **Aucune solution ni aucun indice en ligne** : ne jamais chercher sur Internet de notebooks, discussions, solutions
  ou astuces liés à cette compétition. Tout doit venir de l'analyse des données. La documentation des bibliothèques
  (pandas, scikit-learn…) reste autorisée.
- **Git** : depuis le 02/12/2026, commiter et pousser (`git push`) sans demander d'autorisation à la fin de chaque
  étape, après avoir lancé les tests (aucun commit si un test échoue). Travail direct sur `main`.
- **Kaggle** : ne soumettre que sur demande explicite (limite de 5 soumissions par jour). Les fichiers vont dans
  `submissions/` (exclu de git).
- Répondre et documenter **en français** (notebooks, docstrings, messages de commit).

## Environnement

- Windows, Python 3.13, environnement `.venv` : `.venv\Scripts\python`, `.venv\Scripts\jupyter`, `.venv\Scripts\kaggle`.
- Jeton Kaggle dans `~/.kaggle/access_token` (nouveau format de jeton, pas de `kaggle.json`). Ne jamais l'afficher.
- Données brutes dans `data/raw/` (non versionnées) ; les retélécharger avec
  `.venv\Scripts\kaggle competitions download -c store-sales-time-series-forecasting -p data/raw`.
- **LightGBM ne fonctionne pas** (Visual C++ Redistributable absent) : on utilise `HistGradientBoostingRegressor`
  de scikit-learn.
- Tests : `.venv\Scripts\python -m pytest` (45 tests, ~3 s). Les lancer avant tout commit.
- Calculs longs : un entraînement ≈ 45 s ; une évaluation sur 5 fenêtres ≈ 5 min par modèle simple, ≈ 25 min par
  modèle par horizon (≈ 1 h 40 pour les 4 membres du mélange v4) ; fichier de soumission v4 ≈ 20 min. Les lancer en
  arrière-plan ; `backtest` affiche une ligne par (fenêtre, modèle) terminé. **La mise en veille du PC suspend les
  calculs** (ils reprennent au réveil, résultats intacts). Exécuter un notebook :
  `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/XX.ipynb` (vérifier d'abord la
  syntaxe des cellules d'un notebook généré par script : une erreur en fin de notebook fait perdre l'entraînement).

## Code (`src/`)

- `data.py` : `load_raw`, `build_panel` (grille complète date × magasin × famille à partir du 2015-06-01, avant :
  ventes non enregistrées), correction des promotions non enregistrées (`fix_promo_gaps`, 142 magasin-jours).
  **`known_until`** : dernier jour dont les ventes sont connues. En validation, passer la fin de l'entraînement ;
  pour le modèle final, laisser la valeur par défaut (15/08/2017).
- `features.py` : `build_features(panel, stores, holidays, min_lag=16)`. Toutes les variables issues des ventes ont
  un retard ≥ `min_lag` ; un df construit avec `min_lag = h` ne vaut que pour prévoir les jours 1 à h.
  `FEATURE_GROUPS` (ablation), `add_extra_features` (groupes expérimentaux non retenus).
- `evaluate.py` : `rmse_log` (RMSLE sur cibles en log1p), `BACKTEST_FIT_ENDS` (5 fenêtres de validation),
  `unforeseen_closures` (jours de fermeture imprévisible, exclus du score).
- `model.py` : `fit`/`predict`, règles post-prévision (`apply_dead_rule` : 0 pour les séries sans vente sur 28 jours
  et pour les magasins fermés le dernier jour connu), `baseline`, `gbm`, `gbm_by_horizon` (un modèle par groupe de
  jours, `HORIZON_GROUPS`), `backtest(raw, fit_ends, build_df, models)`. Option `exclude` (de `training_rows`, `fit`,
  `gbm`, `gbm_by_horizon`) : lignes retirées de l'entraînement ; option `params` : hyperparamètres qui remplacent
  ceux de `PARAMS` ; **`exclude=anomalous_rows`** retire les jours de
  fermeture de magasin (`store_closure_days`), retenu depuis le notebook 07 : à passer dans toutes les expériences.
  Option `offset` (de `fit`, `gbm`, `gbm_by_horizon`) : cible relative `y − offset` (ex. `'mean_14'`) ; option
  `features` de `gbm_by_horizon` : fonction df → variables ; options `train_days` / `half_life` de `fit` (transmises
  par `gbm`, `gbm_by_horizon`) : historique raccourci / pondération des lignes récentes (non retenues, notebooks 13-14) ;
  option `target='poisson'` de `fit` (idem) : perte de Poisson sur les ventes brutes, prévision ramenée en log1p
  (non retenue, notebook 16).
  `mask_closure_sales(panel, known_until)` : ventes des jours de fermeture → NaN avant `build_features` (non retenu,
  notebook 10).
- Cible : `y = log1p(sales)` ; prévisions en log puis `expm1`.

## Expériences (`experiments/`) et modèle de référence

- Un script par étude, lancé depuis la racine : `ablation.py`, `extra_features.py` (05), `cleaning.py` (07),
  `tuning.py` (08), `closures.py` (10), `ensembles.py` (11, 13), `training_period.py` (13), `school.py` (15). Option `--horizon` pour
  les modèles par horizon ; `ensembles.py --tag X` écrit dans des fichiers à part (`ensembles_preds_X.pkl`, ex.
  `diversite` : membres « poisson » et « sans id », notebook 16). Scores dans `reports/results/*.csv` (versionnés), prévisions dans `data/processed/*.pkl`
  (non versionnées : `ensembles_preds[_horizon].pkl` contient les membres de la v4 sur les 5 fenêtres).
- **Modèle de référence = v4** : 4 membres par horizon (`ensembles.MEMBERS` « réf g0 », « mf 0,5 g0 », « relatif
  mean_14 », « relatif dow_mean_8w », `exclude=anomalous_rows`), moyenne des log1p ; mélanges recalculés sans
  réentraîner avec `ensembles.blend_scores(preds, {nom: [membres]})`. Fichier final : notebook 12.

## Validation et décision

- **5 fenêtres de 16 jours** (4 quinzaines de juin à août 2017 + 16 → 31/08/2016), entraînement sur les données
  antérieures à chaque fenêtre. Comparer les modèles sur la **RMSLE moyenne hors fermetures imprévisibles**.
- Règle de décision : retenir une variante si elle améliore **au moins 4 fenêtres sur 5** avec un gain moyen
  **≥ 0,005** ; pour une règle rare, aucune fenêtre dégradée et un gain là où elle s'applique. Bruit : ±0,001 d'une
  graine à l'autre, ±0,015 d'une fenêtre à l'autre. Un gain systématique sur 5/5 fenêtres peut justifier une exception
  (à expliquer), **à condition qu'il tienne aussi avec les modèles par horizon / le mélange** : la v5 (5/5 avec le
  retard 16, mais 2/5 sur le mélange) a perdu sur Kaggle.
- La validation classe bien les modèles mais reste optimiste sur le niveau absolu (Kaggle ≈ validation + 0,036 pour
  v1 et v2, + 0,008 pour la v3, + 0,006 pour la v4 : gain v4 de 0,0029 sur Kaggle pour 0,0013 en validation ;
  v5 : −0,0017 en validation mais +0,0007 sur Kaggle).
- L'écart de la v3 (gain 0,030 sur Kaggle contre 0,001 en validation) est **expliqué** (notebook 10) : les
  fermetures d'août 2016 des magasins 18 et 25 avaient appris à la v2 « fin août → presque rien » via `store_nbr` +
  calendrier ; le test tombe à la date anniversaire, aucune fenêtre de validation ne pouvait le voir.
- **Contrôle avant chaque soumission** : comparer, magasin par magasin, le niveau prévu sur le test (moyenne de
  log1p) au niveau récent (19/07 → 15/08/2017) ; un écart > ~0,1 en log doit s'expliquer (cf. notebook 10, partie 1).

## Résultats (03/12/2026)

| Étape | Notebook | Validation (5 fenêtres) | Kaggle public |
|---|---|---|---|
| Référence : moyenne 14 j + jour de semaine | 04 | 0,437 | |
| v1 : gradient boosting, retard 16 j | 03 | 0,3904 | 0,4312 |
| v2 : modèles par horizon (4 groupes) | 06 | 0,3863 | 0,4227 |
| v3 : v2 + entraînement sans les jours de fermeture | 07, 09 | 0,3853 | 0,3928 |
| **v4 : mélange de 4 modèles par horizon (v3, `max_features 0,5`, 2 cibles relatives)** | 11, 12 | **0,3839** | **0,3900** |
| v5 : v4 + pondération des lignes récentes (demi-vie 180 j), non retenue | 13, 14 | 0,3823 | 0,3907 |
| Diagnostic : v4 + SCHOOL relevée dans la Sierra du 24 au 31/08 (`submission_rentree.py`) | 15 | | 0,3915 |
| v6 : v4 entraînée sur l'historique long (2013 →, mois morts masqués, demi-vie 365 j), non retenue | 17, 18 | 0,3796 | 0,3920 |

Constats clés : promotions, identifiants et calendrier sont les variables indispensables (notebook 05) ; aucune
nouvelle variable testée (agrégats, an dernier, pétrole, transactions) n'a d'effet ; les fermetures de magasins
dominent le score quand elles arrivent ; SCHOOL AND OFFICE SUPPLIES (rentrée scolaire) reste la famille la plus mal
prévue. Le biais de niveau est faible (−0,017 en log, ventes prévues à ~96 %) : le corriger ne ferait gagner que 0,0007.
Retirer la période du séisme (avril-mai 2016) dégrade le score (notebook 07). GROCERY II est très sous-estimée (−0,22).
Les hyperparamètres sont sur un plateau : 8 variantes de `PARAMS`, toutes à ±0,001 (notebook 08) ; on garde `PARAMS`.
Une anomalie de l'historique peut être apprise par cœur via identifiant + calendrier et ressortir un an plus tard
(notebook 10). Retirer `dayofyear` dégrade la fenêtre 16 → 31/08/2016 (+0,005) : on le garde.
Ensembles (notebook 11) : la diversité compte plus que le nombre. 3 graines du même modèle : −0,0007 (erreurs
corrélées à 0,994) ; la cible relative (`y − mean_14`, `y − dow_mean_8w`), moins bonne seule (+0,002 / +0,006), apporte
le plus en mélange (corrélation 0,97-0,98). Mélange retenu, `experiments/ensembles.py` : `MEMBERS` « réf g0 »,
« mf 0,5 g0 », « relatif mean_14 », « relatif dow_mean_8w », moyenne simple des log1p.
Période (notebook 13) : raccourcir l'historique dégrade ; pondérer par `half_life=180` aide (−0,0030 retard 16, 5/5 ;
−0,0017 sur le mélange, 2 améliorées / 3 neutres) ; **mais Kaggle +0,0007 (v5) : non retenu**, la v4 reste le meilleur
modèle. Leçon : un gain concentré sur 2 fenêtres ne suffit pas, même sans dégradation ; s'en tenir à la règle des
4 fenêtres sur 5. 90 j surpondère le séisme et casse la fenêtre 2016 (+0,022). Options de `fit` : `train_days`,
`half_life` (non utilisées).

Décomposition de l'erreur du mélange v4 (revue du 03/12/2026, `ensembles_preds_horizon.pkl`) :
- erreur presque plate sur l'horizon (0,370-0,377 aux jours 1-4, 0,400 au jour 16) : découper davantage les
  premiers jours rapporterait ≤ 0,001 → **groupes d'horizon plus fins abandonnés** ;
- SCHOOL AND OFFICE SUPPLIES : RMSLE 0,889 (biais −0,27) sur 31/07 → 15/08/2017, contre 0,375 pour le reste ;
  rentrée 2017 plus précoce et plus forte qu'en 2016 (log1p moyen du 01 au 15/08 : 1,51 contre 0,87) ; en 2016 la
  hausse a duré jusqu'au début septembre, donc **le test tombe en plein pic**. Deux calendriers dans les données :
  pic avril-mai (~21 magasins, Costa) ou août-septembre (~30, Sierra) ;
- GROCERY II : biais négatif sur 4 fenêtres sur 5 ; retirer tous les biais famille × fenêtre (oracle) ne ferait
  gagner que 0,0064 au total ;
- erreurs des 4 membres corrélées à 0,972-0,994 : le mélange manque de diversité.

Rentrée scolaire (notebook 15) : dans la Sierra (~30 magasins, pic août-septembre ; `season_stores` du notebook),
2017 a ~5 jours d'avance sur 2016 et une amplitude ×1,6 en log ; pic attendu vers le 31/08 alors que la v4 prévoit un
niveau plat (~2,6). La v4 surestimait la fin août 2016 et sous-estimait la montée 2017. **Aucune correction ne passe
la validation** : analogue saisonnier (multiplicatif ou additif) et variables « an dernier » (`school.py`) aident en
2016 mais dégradent 31/07 → 15/08/2017 (+0,023 sur la famille) : la date d'une rentrée ne se prévoit pas avec deux
rentrées d'historique. Enjeu sur le test : 1,7 % des lignes, 0,005 à 0,02 de RMSLE dans un sens inconnu (mesurable
seulement par une soumission de diagnostic). **Soumission de diagnostic : 0,3915 contre 0,3900** (240 lignes
relevées de +0,01 à +0,72 en log) : la partie publique couvre bien ces jours, et la rentrée 2017 n'a pas continué à
monter comme en 2016 ; la v4 n'y sous-estime pas. Ne pas corriger la rentrée, et ne pas tenter l'inverse (ce serait
régler le modèle sur le classement public). Le 16/08/2017 a des promotions hors de tout l'historique 2017
(SCHOOL 13,6 contre 3,0 au plus ; PRODUCE 223 contre 112) : risque noté, sans action.

Diversité (notebook 16, retard 16) : le membre « poisson » est le plus différent (erreurs corrélées à 0,93-0,96)
mais biaisé (+0,07 en log : log1p de la moyenne > moyenne des log1p) ; mélange v4 + poisson −0,0009 (2 fenêtres
améliorées, 3 neutres), même débiaisé : non retenu. « sans id » dégrade la fenêtre 2016 (+0,078 seul, +0,007 en
mélange) : non retenu. GROCERY II : saut de niveau début mai 2017 (≈ 2,5 → 2,9 en log), rattrapé lentement par le
modèle (biais de juin-juillet), absorbé à la dernière fenêtre (+0,05) : pas d'action.

Réflexion approfondie (03/12/2026, prévisions du mélange v4) : plancher Poisson ~0,26 (bruit de comptage) ; oracle
« niveau réel série × fenêtre » 0,345, mais le biais d'une série ne persiste pas d'une fenêtre à l'autre (corr. −0,05
à 0,17 : corriger par le biais passé n'apporte rien) ; calibration déjà bonne (écarts ≤ 0,03 par tranche) ; chocs
communs famille × jour −0,013 et magasin × jour −0,011 (oracles), sans lien avec l'intensité des promotions ; mélanges
supplémentaires (+ retard 16, + demi-vie, + Poisson) ±0,001 ; pires dates = fêtes et ponts, absents du test. Le
16/08/2017 : v4 +0,16 en log au-dessus du mercredi suivant (promotions hors historique), cohérent avec sa réponse
aux fortes promotions en validation : pas de correction. **Le modèle est proche de son plafond avec les données
actuelles : seule source inexploitée, l'historique 2013 → mai 2015** (21 familles saines, ~1,0 M de lignes ; 12
familles à mois morts ; promotions inconnues avant le 01/04/2014). Options : `build_panel(mask_dead=True,
promo_start=PROMO_START, start=LONG_START)`, `fit(train_start=...)`, `experiments/long_history.py` (notebook 17) ;
groupe de variables « niveau » (moyennes exponentielles, médiane, moyenne des jours avec vente).

Variables « niveau » (retard 16) : −0,0003, 2 fenêtres sur 5 : non retenues.
Historique long (notebook 17) : panel seul −0,0001 ; entraînement dès 2013-06 −0,0030 (5/5) ; avec demi-vie 365 j
−0,0042 (5/5). Par horizon, chaque membre v4 gagne ; **mélange des 4 membres longs 0,3796 contre 0,3839 (−0,0043,
5/5 fenêtres)** ; mélange court + long (8 membres) −0,0028 seulement. Exception à la règle (gain systématique au
retard 16 et dans le mélange) : v6 préparée (`notebooks/archives/18_soumission_v6.ipynb`, contrôles magasin bons : aucun écart
> 0,1, v6 − v4 ≤ 0,011). **Mais Kaggle 0,3920 contre 0,3900 (+0,0020) : v6 non retenue, la v4 reste le meilleur
modèle.** Deuxième fois (après la v5) qu'un changement de pondération temporelle / période d'entraînement gagne
5/5 en validation et perd sur Kaggle : la partie publique (fin août 2017, rentrée, promotions hors historique du
16/08) réagit mal à un poids accru du passé lointain. Leçon : se méfier des variantes « période / poids » ; la
validation ne les départage pas fiablement.

Fins d'août 2014 et 2015 (`experiments/august_windows.py`, panel long, retard 16, une seule fois 14 mois / 26 mois
d'historique) : il faut d'abord retirer les lignes imprévisibles (`clean_scores` : mois morts, séries sans vente sur
28 j, magasins pas encore ouverts ; 42 % des lignes en 2014, 14 % en 2015). **Faux zéros magasin × famille avant
mi-2015, surtout PRODUCE** (228 magasin-mois en 2013, 115 en 2014, 121 en 2015, aucun ensuite) : non masqués par
`mask_dead_months` (qui ne voit que les mois morts de toute une famille), donc présents dans l'entraînement de la v6.
Résultats hors PRODUCE (12 derniers mois / tout / demi-vie 365 / demi-vie 180) : 2014 0,4135 / 0,3837 / 0,3824 /
0,3840 ; 2015 0,4357 / 0,4326 / 0,4324 / 0,4300. **La pondération ne perd pas en fin d'août** (neutre ou légèrement
favorable), et plus d'historique aide nettement. Ces fenêtres n'expliquent donc pas les pertes Kaggle de la v5 et de
la v6 : écarts de 0,0007 et 0,002 probablement dans le bruit du classement public (une partie des 16 jours), ou
propres à 2017. Décision : on garde la v4 (meilleur score Kaggle constaté).

## État du projet (04/12/2026) : clôturé

- Projet clôturé à la demande de l'utilisateur. **Soumission finale : v4** (`submissions/submission_v4_melange.csv`,
  Kaggle 0,3900), sélectionnée comme soumission finale sur Kaggle le 04/12/2026.
- Synthèse : `reports/synthese.md` ; tableau des résultats dans `README.md`.
- `notebooks/` ne garde que la chaîne v4 (01, 04, 05, 06, 07, 11, 12 ; le 12 fabrique le fichier v4 et compare à la
  v3 seulement si son fichier existe). Les autres numéros cités dans ce fichier sont dans `notebooks/archives/`
  (chemins relatifs adaptés : `../..`).

## Si le projet reprend

1. Masquer les faux zéros magasin × famille (PRODUCE 2013-2015) dans le panel long, puis v6 bis (≈ 3 h de calcul,
   1 soumission Kaggle).
