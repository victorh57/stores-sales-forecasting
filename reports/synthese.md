# Synthèse du projet — Store Sales Forecasting

Prévoir les ventes journalières de 54 magasins × 33 familles de produits (1 782 séries) de la chaîne équatorienne
Favorita, sur 16 jours (16 → 31/08/2017). Métrique : RMSLE. Contrainte que nous nous sommes fixée : aucune solution
ni aucun indice en ligne, tout vient de l'analyse des données.

**Modèle final : v4, RMSLE 0,3839 en validation, 0,3900 sur le classement public Kaggle** (0,4312 pour la première
soumission).

## Le modèle final (v4)

- **Données** : grille complète date × magasin × famille à partir du 01/06/2015 (avant, des familles entières ont
  des ventes non enregistrées) ; promotions non enregistrées corrigées (142 magasin-jours) ; cible `log1p(sales)`.
- **Variables** : retards et moyennes glissantes des ventes (toutes avec un retard ≥ au jour prévu), promotions,
  identifiants magasin et famille, calendrier, fêtes, caractéristiques des magasins.
- **Modèle** : gradient boosting (`HistGradientBoostingRegressor`), un modèle par groupe de 4 jours de l'horizon,
  entraîné sans les jours de fermeture de magasin.
- **Mélange** de 4 variantes, moyenne des log1p : modèle de base, `max_features = 0,5`, et deux cibles relatives
  (`y − moyenne sur 14 j`, `y − moyenne du jour de semaine sur 8 semaines`).
- **Règles** : 0 pour les séries sans vente sur 28 jours et pour les magasins fermés le dernier jour connu.

## Ce qui a marché

| Étape | Gain en validation | Kaggle public |
|---|---|---|
| Gradient boosting à retard 16 contre moyenne + jour de semaine | 0,437 → 0,3904 | 0,4312 |
| Un modèle par groupe de jours de l'horizon (notebook 06) | → 0,3863 | 0,4227 |
| Entraînement sans les jours de fermeture de magasin (07) | → 0,3853 | **0,3928** |
| Mélange de 4 modèles divers (11) | → 0,3839 | **0,3900** |

Le plus gros gain Kaggle (−0,030) vient du retrait des jours de fermeture, alors qu'il ne valait que 0,001 en
validation. Le notebook 10 l'explique : les fermetures d'août 2016 des magasins 18 et 25 avaient appris au modèle
« fin août → presque rien » via l'identifiant du magasin et le calendrier ; le test tombant à la date anniversaire,
aucune fenêtre de validation ne pouvait le voir. **Une anomalie de l'historique peut être apprise par cœur et
ressortir un an plus tard.**

## Ce qui n'a pas marché

- **Nouvelles variables** (agrégats, « an dernier », pétrole, transactions, variables de niveau) : aucun effet.
- **Hyperparamètres** : 8 variantes, toutes à ±0,001 (plateau).
- **Groupes d'horizon plus fins** : erreur presque plate sur l'horizon, gain possible ≤ 0,001.
- **Rentrée scolaire** (SCHOOL AND OFFICE SUPPLIES, la famille la plus mal prévue) : aucune correction ne passe la
  validation ; deux rentrées d'historique ne suffisent pas à prévoir la date d'une rentrée. Une soumission de
  diagnostic (0,3915) a montré que la v4 ne sous-estimait pas la rentrée 2017 sur la partie publique.
- **Diversité supplémentaire** (perte de Poisson, modèle sans identifiants) : biais ou dégradations, non retenue.
- **Pondérer les lignes récentes** (v5, demi-vie 180 j) et **l'historique long 2013-2015** (v6, demi-vie 365 j) :
  −0,0016 et −0,0043 en validation, sur les 5 fenêtres, mais +0,0007 et +0,0020 sur Kaggle (0,3907 et 0,3920).
  Des fenêtres supplémentaires de fin août (2014, 2015) ne montrent pas de perte due à la pondération : ces écarts
  sont probablement du bruit du classement public, qui ne couvre qu'une partie des 16 jours. Nous gardons la v4,
  seule dont le meilleur score est constaté.

## Où est l'erreur restante

Diagnostic sur les prévisions de la v4 (réflexion approfondie, 03/12/2026) :
- plancher de bruit de comptage (Poisson) ≈ 0,26 : une grande part de l'erreur est irréductible ;
- connaître le niveau réel de chaque série sur la fenêtre ramènerait à 0,345, mais le biais d'une série ne persiste
  pas d'une fenêtre à l'autre : il ne se prévoit pas ;
- calibration déjà bonne, chocs communs famille × jour et magasin × jour sans lien avec les promotions ;
- les pires jours sont des fêtes et des ponts, absents du test.

Le modèle est proche de son plafond avec ces données.

## Leçons de méthode

1. **Une validation sur plusieurs fenêtres et une règle de décision écrite à l'avance** (au moins 4 fenêtres sur 5,
   gain ≥ 0,005) évitent de retenir du bruit. Les écarts de ±0,001 entre graines et de ±0,015 entre fenêtres
   fixent l'échelle de ce qui est mesurable.
2. **La validation classe bien les grands changements, pas les petits.** En dessous de ~0,005, ni la validation
   ni le classement public ne départagent deux modèles de façon fiable.
3. **Ne pas régler le modèle sur le classement public** : une soumission de diagnostic sert à mesurer, pas à
   choisir une correction.
4. **Chercher les anomalies des données** (fermetures, promotions non enregistrées, faux zéros) rapporte plus que
   de nouvelles variables. Reste connu : des faux zéros par magasin (PRODUCE, 2013-2015) que le panel long ne
   masque pas encore.

## Pour aller plus loin

- Masquer les faux zéros magasin × famille dans le panel long, puis refaire la v6.
- Avec plus d'années d'historique, modéliser explicitement la rentrée scolaire (Sierra et Costa).

Détails : les notebooks de la chaîne v4 dans `notebooks/` (01, 04, 05, 06, 07, 11, et 12 qui fabrique le fichier),
les études non retenues et anciennes soumissions dans `notebooks/archives/` ; scripts dans `experiments/`, scores
dans `reports/results/`.
