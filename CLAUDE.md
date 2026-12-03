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
- Tests : `.venv\Scripts\python -m pytest` (38 tests, ~3 s). Les lancer avant tout commit.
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
  par `gbm`, `gbm_by_horizon`) : historique raccourci / pondération des lignes récentes (non retenues, notebooks 13-14).
  `mask_closure_sales(panel, known_until)` : ventes des jours de fermeture → NaN avant `build_features` (non retenu,
  notebook 10).
- Cible : `y = log1p(sales)` ; prévisions en log puis `expm1`.

## Expériences (`experiments/`) et modèle de référence

- Un script par étude, lancé depuis la racine : `ablation.py`, `extra_features.py` (05), `cleaning.py` (07),
  `tuning.py` (08), `closures.py` (10), `ensembles.py` (11, 13), `training_period.py` (13). Option `--horizon` pour les
  modèles par horizon. Scores dans `reports/results/*.csv` (versionnés), prévisions dans `data/processed/*.pkl`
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

## En cours (03/12/2026)

- Plan revu (ci-dessous) ; prochaine étape : étape 1, notebook 15 (diagnostic de la rentrée scolaire).

## Prochaines étapes

Plan issu de la revue du 03/12/2026. Tri rapide avec `gbm()` (retard 16), confirmation des variantes retenues avec
`gbm_by_horizon`, toujours avec `exclude=anomalous_rows` ; vérifier ensuite que le gain survit au mélange v4
(`ensembles.blend_scores`).

1. **Rentrée scolaire (SCHOOL AND OFFICE SUPPLIES), priorité** : notebook 15 de diagnostic (profils 2015-2017 par
   groupe de magasins, erreur v4 jour par jour sur les fenêtres 2016-08 et 2017-07-31, prévision v4 du test comparée
   au profil 2016). Variables candidates dans `add_extra_features` : « an dernier » (`ly_level`, `ly_ramp`, jugées
   jusqu'ici sur la moyenne globale seulement), calendrier scolaire du magasin déduit des ventes ≤ `known_until`,
   écart de niveau à l'an dernier. Script `experiments/school.py` avec scores globaux **et** de la famille.
   Critère « règle rare » : gain sur la famille, aucune fenêtre dégradée au global.
2. **Un membre différent pour le mélange** : tri au retard 16 en mélangeant chaque candidat aux membres de
   `ensembles_preds.pkl`. Candidats : perte Poisson sur les ventes brutes (option `target` à ajouter à `fit`),
   modèle sans identifiants. Retenu si le mélange s'améliore sur 4 fenêtres sur 5.
3. **GROCERY II** : diagnostic court du biais négatif ; n'agir que si la cause est nette.
4. Soumission v6 (sur demande) : contrôle magasin par magasin + contrôle spécifique de SCHOOL sur le test.
