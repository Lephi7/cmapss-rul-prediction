# Réseau de neurones récurrent (RNN) pour la RUL — démarche et résultats (FD001)

Partie du projet : Antoine Blackburn. Code : `main_rnn.py`, `config_rnn.py`, `src/sequences.py`,
`src/models/rnn.py`, `src/experiences_rnn.py`, `src/plot_rnn.py`. Sorties : `results/rnn/`.

Ce document explique **ce qui a été fait, pourquoi, et dans quel ordre**, y compris les corrections
faites en cours de route. Tous les chiffres viennent de `results/rnn/journal_execution.txt`
(copie de la console) et des fichiers CSV du même dossier.

---

## 1. Objectif et lien avec la proposition

La proposition compare une méthode de référence (régression linéaire), une méthode à noyau (SVR gaussien)
et un réseau de neurones pour prédire la durée de vie restante (RUL) des 100 moteurs de test de FD001,
avec la RMSE et des graphiques RUL prédite vs réelle. Le réseau de neurones retenu est un
**réseau récurrent**, parce que les données sont des **séries temporelles** : chaque moteur est une
suite de cycles, et la dégradation se lit dans l'évolution des capteurs plus que dans un cycle isolé.

Pour que la comparaison soit **équitable**, tout ce qui ne dépend pas du modèle est repris tel quel du
code de l'équipe : mêmes données, même prétraitement, même plafond de RUL, même validation croisée,
mêmes métriques.

## 2. Pourquoi un réseau récurrent (cours S10)

- Un réseau « usuel » (perceptron multicouche, S7) traite chaque donnée indépendamment des précédentes.
  La régression linéaire et le SVR de l'équipe voient donc **un seul cycle** à la fois.
- Un **réseau récurrent** a des connexions avec ses valeurs précédentes. À chaque cycle *t*, il combine
  la mesure $x_t$ et son état interne $h_{t-1}$ pour produire $h_t$. On l'entraîne en le **déroulant**
  dans le temps (même cellule, mêmes poids à chaque cycle), avec la rétropropagation habituelle.
- Le cours présente trois cellules, toutes comparées ici :
  - **RNN simple** : perd facilement l'information éloignée dans la séquence.
  - **LSTM** : ajoute une cellule de mémoire contrôlée par des portes (entrée, oubli, sortie).
  - **GRU** : simplification du LSTM (entrée et oubli combinés), compromis complexité / performance.
- Le cours met aussi en garde : ces modèles sont longs à entraîner et ont tendance à **surapprendre**
  sur de petits jeux de données. FD001 est petit (100 moteurs), d'où le dropout, l'arrêt précoce et la
  validation croisée par moteur.

## 3. Données et prétraitement (repris de l'équipe)

| Élément | Choix | Origine dans le code de l'équipe |
|---|---|---|
| Lecture des fichiers | `load_data()` | `src/data.py` |
| Cible RUL d'entraînement | dernier cycle − cycle actuel | `prepare_RUL()`, `src/data.py` |
| Plafond de RUL | 125 cycles (moteur « sain » au-dessus) | `PLAFOND`, `config.py`, `clip_rul()` |
| Capteurs | retrait des variables constantes (variance < 1e-4) → **14 capteurs** gardés | `build_preprocessor()`, `src/preprocessing.py` |
| Mise à l'échelle | standardisation (moyenne 0, écart-type 1) | `build_preprocessor()` |

Les 10 variables retirées sont les 3 réglages opérationnels et les capteurs 1, 5, 6, 10, 16, 18 et 19,
qui sont constants ou quasi constants dans FD001 (une seule condition de vol, variance < 1e-4). Le prétraitement est toujours **ajusté sur
les moteurs d'entraînement seulement** (sur ceux du pli en validation croisée), puis appliqué aux autres.

## 4. Mise en séquences : fenêtres de cycles (`src/sequences.py`)

Le réseau lit une **fenêtre** des *W* derniers cycles d'un moteur (forme *W* × 14) et prédit la RUL
(plafonnée) au **dernier cycle** de la fenêtre. La fenêtre glisse d'un cycle à la fois.

- On crée une fenêtre qui se termine à **chaque** cycle de chaque moteur. Pour les *W*−1 premiers
  cycles, il n'y a pas assez d'historique : on complète le début en répétant la première mesure
  (*padding*).
- Il y a donc **un exemple par ligne du fichier** (20 631 exemples d'entraînement), exactement comme
  pour la régression linéaire et le SVR. La « RMSE CV » est calculée sur **les mêmes cycles** pour
  toutes les méthodes et pour toutes les longueurs *W* testées.
- Au test, on utilise la **dernière fenêtre** de chaque moteur, c'est-à-dire ses *W* derniers cycles
  observés. C'est l'équivalent séquentiel de `test.groupby("engine_id").last()` dans `main.py`.
  Le moteur de test le plus court a 31 cycles : avec *W* > 31, certains moteurs de test sont complétés,
  ce que le réseau a appris à traiter pendant l'entraînement.

## 5. Modèle (`src/models/rnn.py`)

```
fenêtre (W cycles × 14 capteurs)
   → couche(s) récurrente(s) RNN / LSTM / GRU, H unités
   → état après le dernier cycle h_W        (résumé de toute la fenêtre)
   → dropout → couche dense H/2 + ReLU      (petit perceptron multicouche, S7)
   → 1 neurone linéaire                     (régression)
```

## 6. Entraînement

| Élément | Choix | Justification |
|---|---|---|
| Fonction de perte | erreur quadratique moyenne (MSE) | régression (S7), cohérente avec la RMSE évaluée |
| Cible | RUL / 125 (entre 0 et 1) | gradients d'ordre de grandeur raisonnable, puis on remultiplie par 125 |
| Optimiseur | Adam, taux 0,001 | descente du gradient avec taux adaptatif (S8, `solver='adam'` de scikit-learn) |
| Mini-lots | 256 fenêtres, mélangées à chaque époque | compromis lots / en ligne (S7) |
| Dropout | 0,2 au départ, 0,1 après l'étape 2b | régularisation (S8) |
| Écrêtage du gradient | norme max. 1 | évite l'explosion du gradient, problème connu des réseaux récurrents (S10) |
| Arrêt précoce | patience 10 époques, max. 100 | on garde les poids de la meilleure époque sur des moteurs mis de côté |
| Sortie | bornée à [0, 125] | une RUL négative ou au-dessus du plafond appris n'a pas de sens |
| Reproductibilité | graine fixée (`fixer_graine`) | mêmes poids initiaux et même ordre des mini-lots |

## 7. Protocole de validation

Même validation croisée que l'équipe (`src/validation.py`) : **GroupKFold à 5 plis par moteur**. Un
moteur est soit en entraînement, soit en validation, jamais les deux. Sinon, des cycles presque
identiques d'un même moteur seraient des deux côtés et l'erreur serait sous-estimée.

L'arrêt précoce demande ses propres moteurs de validation. Dans chaque pli, 15 % des moteurs
d'entraînement sont donc mis de côté pour lui :

```
100 moteurs train ─┬─ 20 moteurs : validation du pli (UNIQUEMENT pour la RMSE CV)
                   └─ 80 moteurs ─┬─ 68 : correction des poids
                                  └─ 12 : arrêt précoce (choix de l'époque)
```

La RMSE CV est donc mesurée sur des moteurs qui n'ont servi à aucune décision d'entraînement.

**Règle suivie partout : le jeu de test ne sert à aucun choix** (cellule, hyperparamètres, nombre
d'époques, graines). Il est utilisé une seule fois, à l'étape 3.

## 8. Étape 1 · RNN simple vs LSTM vs GRU

Mêmes hyperparamètres de départ pour les trois cellules (`BASE` dans `config_rnn.py`) : fenêtre de
30 cycles, 64 unités, 1 couche, dropout 0,2, Adam 0,001.

| Cellule | RMSE CV (5 plis) | Écart-type entre plis | Époques retenues par pli |
|---|---|---|---|
| RNN simple | 15,10 | 1,19 | 26, 11, 14, 36, 27 |
| LSTM | 13,67 | 0,45 | 11, 11, 12, 17, 13 |
| **GRU** | **13,25** | 0,44 | 8, 16, 5, 4, 13 |

![Étape 1](../results/rnn/etape1_comparaison_cellules.png)

**Lecture.**
- Le RNN simple est nettement moins bon, et c'est aussi le plus instable d'un pli à l'autre
  (écart-type 1,19). C'est ce que prédit le cours : sans mémoire contrôlée, l'information des premiers
  cycles de la fenêtre se perd, et le gradient circule mal dans le réseau déroulé.
- LSTM et GRU sont proches (écart de 0,42, du même ordre que la variation entre plis). On retient le
  **GRU**, qui a la plus petite RMSE CV et moins de paramètres (le cours le décrit comme un LSTM
  simplifié). Sur un jeu de 100 moteurs, un modèle plus simple est aussi moins exposé au surapprentissage.

## 9. Étape 2 · Recherche en grille (GRU)

Grille de 3 × 2 × 2 = 12 combinaisons, chacune évaluée par la même validation croisée à 5 plis :
longueur de fenêtre *W* ∈ {20, 30, 40}, taille cachée *H* ∈ {32, 64}, nombre de couches ∈ {1, 2}.

| *W* | *H* | couches | RMSE CV |  | *W* | *H* | couches | RMSE CV |
|---|---|---|---|---|---|---|---|---|
| 20 | 32 | 1 | 15,71 |  | 20 | 32 | 2 | 15,56 |
| 20 | 64 | 1 | 15,06 |  | 20 | 64 | 2 | 15,26 |
| 30 | 32 | 1 | 14,03 |  | 30 | 32 | 2 | 13,87 |
| 30 | 64 | 1 | 13,25 |  | 30 | 64 | 2 | 13,25 |
| 40 | 32 | 1 | 12,91 |  | 40 | 32 | 2 | 12,91 |
| **40** | **64** | **1** | **12,24** |  | 40 | 64 | 2 | 12,30 |

![Étape 2](../results/rnn/etape2_recherche_grille.png)

**Lecture.**
- **La longueur de fenêtre est le facteur le plus important** : de 15,1 à 12,2 en passant de 20 à 40
  cycles. Plus d'historique aide le réseau à distinguer le bruit des capteurs d'une vraie tendance de
  dégradation, ce qui confirme l'intérêt d'un modèle séquentiel pour ce problème.
- 64 unités valent mieux que 32 à toutes les longueurs.
- **Une 2e couche n'apporte rien** (12,30 contre 12,24) et double presque le temps d'entraînement :
  on garde 1 couche, le modèle le plus simple à performance égale.
- La configuration W = 30, H = 64, 1 couche a été entraînée deux fois (étapes 1 et 2) et donne
  exactement le même résultat (13,25, mêmes époques). L'entraînement est donc bien **reproductible**.

Le gagnant (*W* = 40) est **à la borne** de la grille : la vraie meilleure longueur pourrait être plus
grande. On fait donc une recherche fine autour de ce gagnant, comme l'équipe l'a fait pour le SVR
(`GRILLE_MEILLEUR_SVR_FINE` dans `config.py`).

**Courbes d'apprentissage** du gagnant (une courbe par pli) :

![Courbes d'apprentissage](../results/rnn/etape2_courbes_apprentissage.png)

L'erreur sur les moteurs d'entraînement continue de baisser (jusqu'à ~9 cycles), mais celle sur les
moteurs d'arrêt précoce plafonne vers 12-13 cycles après une dizaine d'époques. C'est le
**surapprentissage** dont le cours avertit pour les réseaux récurrents sur de petits jeux de données.
L'arrêt précoce garde l'époque où l'erreur des moteurs mis de côté est la plus basse (points).
Note : la courbe « entraînement » est mesurée pendant l'époque, avec le dropout actif ; elle est donc
un peu pessimiste.

## 10. Étape 2b · Recherche fine autour du gagnant

Grille de 3 × 3 = 9 combinaisons autour du gagnant de l'étape 2 (GRU, *H* = 64, 1 couche) :
*W* ∈ {40, 50, 60} et dropout ∈ {0,1 ; 0,2 ; 0,3}.

| *W* \ dropout | 0,1 | 0,2 | 0,3 |
|---|---|---|---|
| 40 | 12,07 | 12,24 | 12,47 |
| **50** | **11,55** | 11,56 | 11,79 |
| 60 | 11,80 | 11,61 | 11,62 |

![Étape 2b](../results/rnn/etape2b_recherche_grille.png)

**Lecture.**
- L'erreur baisse jusqu'à **50 cycles** puis ne s'améliore plus à 60. L'optimum n'est plus à la borne
  de la grille, donc on arrête l'exploration de *W* ici.
- Le dropout a peu d'effet : 0,1 et 0,2 sont à égalité à *W* = 50 (11,55 contre 11,56, un écart bien
  plus petit que la variation entre plis, ±0,5). La règle « plus petite RMSE CV » retient 0,1.
- Le cas *W* = 40, dropout 0,2 est le gagnant de l'étape 2. Recalculé ici avec la version finale du
  code, il redonne exactement 12,24 et les mêmes époques : 2e vérification de reproductibilité.

**Modèle retenu** (`results/rnn/choix_hyperparametres.json`) : **GRU, fenêtre de 50 cycles, 64 unités,
1 couche, dropout 0,1, Adam 0,001**, RMSE CV = 11,55 ± 0,52. Les époques retenues par l'arrêt
précoce dans les 5 plis sont 8, 18, 5, 15 et 9, de médiane **9 époques**.

## 11. Étape 3 · Modèle final et évaluation sur le test

- Le modèle final est entraîné sur **les 100 moteurs d'entraînement** (prétraitement réajusté sur les
  100). Il n'y a plus de moteurs pour l'arrêt précoce, donc on entraîne exactement le nombre d'époques
  médian trouvé en validation (9).
- Un réseau dépend de son initialisation aléatoire. On l'entraîne donc avec **5 graines** différentes
  et on rapporte la **moyenne ± écart-type** : c'est le résultat principal, à comparer aux autres
  méthodes. On rapporte aussi, à part, l'**ensemble** des 5 réseaux (moyenne de leurs prédictions,
  même idée que le bagging de la S11).
- Le test est utilisé **une seule fois**, ici, avec les mêmes métriques que `src/experiences.py`, plus
  le score asymétrique du challenge NASA (voir plus bas).

| Graine | RMSE | MAE | RMSE plafonnée | RMSE critique | Score NASA |
|---|---|---|---|---|---|
| 0 | 15,91 | 11,67 | 14,17 | 4,19 | 324,8 |
| 1 | 16,28 | 11,71 | 14,61 | 3,93 | 331,7 |
| 2 | 14,41 | 10,70 | 13,31 | 3,91 | 376,7 |
| 3 | 15,91 | 11,56 | 14,36 | 4,09 | 328,5 |
| 4 | 14,54 | 10,79 | 13,11 | 3,70 | 323,5 |
| **Moyenne ± é.-t.** | **15,41 ± 0,87** | **11,29 ± 0,50** | **13,91 ± 0,66** | **3,96 ± 0,19** | **337 ± 22** |
| Ensemble des 5 | 15,08 | 11,05 | 13,54 | 3,69 | 310,9 |

![Prédictions test](../results/rnn/predictions_test.png)

## 12. Comparaison avec les autres méthodes

La régression linéaire, Ridge et le SVR sont **relancés avec le code de l'équipe** (`tester_variantes`,
`config.py`). Comme dans `main.py`, on garde le meilleur de chaque famille **selon la RMSE CV**.

| Méthode (variante retenue par la CV) | RMSE CV | RMSE test | MAE | RMSE plafonnée | RMSE critique | Score NASA |
|---|---|---|---|---|---|---|
| Ridge, MinMax | 21,66 | 21,89 | 17,59 | 20,80 | 23,97 | 1 295 |
| SVR RBF, ACP 95 % | 18,54 | 18,48 | 13,15 | 17,67 | 15,14 | 1 166 |
| **RNN GRU, moyenne 5 graines** | **11,55** | **15,41 ± 0,87** | **11,29** | **13,91** | **3,96** | **337** |
| RNN GRU, ensemble 5 graines | 11,55 | 15,08 | 11,05 | 13,54 | 3,69 | 311 |

![Comparaison des méthodes](../results/rnn/comparaison_methodes.png)

**Pourquoi la comparaison est équitable.**
- Mêmes données, même prétraitement (`build_preprocessor`), même plafond de 125, mêmes métriques.
- `GroupKFold` (sans mélange) découpe les moteurs de façon déterministe, donc **les mêmes 5 plis de
  moteurs** pour toutes les méthodes. Grâce aux fenêtres complétées (section 4), la RMSE CV est aussi
  calculée **sur les mêmes 20 631 cycles**. Les RMSE CV des quatre lignes sont donc directement
  comparables.
- Au test, chaque méthode prédit une RUL par moteur, au moment où son observation s'arrête. La seule
  différence est l'information utilisée : le dernier cycle pour la régression et le SVR, les 50 derniers
  cycles pour le RNN. C'est précisément ce que la comparaison cherche à mesurer.

**Lecture.**
- Le RNN est meilleur que le SVR sur **toutes** les métriques. La RMSE baisse de 18,5 à 15,4 (−17 %),
  et la RMSE plafonnée de 17,7 à 13,9 (−21 %). L'écart dépasse largement la variation due à la graine
  (±0,9) : même la pire graine (16,28) bat le SVR.
- La plus grosse différence est dans la **zone critique** (moteurs à moins de 50 cycles de la panne,
  30 moteurs). L'erreur passe de 15,1 cycles (SVR) à **4,0 cycles** (RNN). C'est la zone qui compte le
  plus pour planifier la maintenance.
- Le **score NASA**, qui pénalise surtout les prédictions tardives (panne avant la maintenance prévue),
  est divisé par ~3,5 (1 166 → 337).
- Ce résultat répond à la question de la proposition (« les méthodes non linéaires permettent-elles de
  mieux prédire que la régression linéaire ? »). Oui : SVR mieux que Ridge, et le modèle séquentiel
  encore mieux, parce qu'il exploite la **tendance** sur plusieurs cycles et pas seulement un état
  bruité à un instant.

## 13. Analyse des erreurs du RNN

Erreur de l'ensemble des 5 graines selon la vraie RUL des moteurs de test :

| RUL réelle | Nb moteurs | RMSE | Biais moyen (prédite − réelle) |
|---|---|---|---|
| 0 à 49 | 30 | 3,7 | +0,1 |
| 50 à 99 | 36 | 16,1 | +1,4 |
| 100 à 124 | 23 | 15,2 | −6,7 |
| 125 et plus | 11 | 26,6 | −25,8 |

- **Près de la panne, le réseau est très précis et sans biais.** Plus loin de la panne, l'erreur
  augmente, ce qui est attendu : les premiers signes de dégradation sont faibles par rapport au bruit
  des capteurs.
- **Les 11 moteurs dont la vraie RUL dépasse 125** expliquent une bonne part de la RMSE. Comme pour
  toutes les méthodes du projet, la cible est plafonnée à 125 : le réseau a appris à répondre « au
  plus 125 », c'est-à-dire « moteur sain ». C'est un choix de modélisation, pas un défaut d'apprentissage :
  un moteur sain ne montre pas encore de dégradation, donc rien dans les capteurs ne permet de savoir
  s'il lui reste 130 ou 200 cycles. C'est pourquoi la RMSE plafonnée (13,9) est la plus représentative.
- La figure des **trajectoires** montre le même comportement au fil du temps pour les 4 moteurs de test
  observés le plus longtemps. La prédiction reste proche de 125 tant que le moteur est sain, puis
  descend avec la vraie RUL. Quand elle se trompe, c'est plutôt du côté **prudent** (moteur 93 :
  prédiction ~48 pour une vraie RUL de 85), ce qui est préférable en maintenance.

![Trajectoires](../results/rnn/trajectoires_test.png)

**À propos de l'écart entre RMSE CV (11,55) et RMSE test (15,41).** Les deux ne mesurent pas la
même chose. La RMSE CV porte sur **tous les cycles** des moteurs de validation, avec une cible
plafonnée : elle inclut beaucoup de cycles « sains » (cible 125) et de cycles proches de la panne,
deux zones où le RNN est très précis. La RMSE test porte sur **un seul cycle par moteur**, souvent en
milieu de vie (la zone la plus difficile, tableau ci-dessus), avec la vraie RUL non plafonnée.

Pour le vérifier, `diagnostic_rnn.py` évalue les modèles finaux sur **tous les cycles des moteurs de
test**, cible plafonnée, c'est-à-dire mesurés comme la CV. Ce diagnostic est fait après tous les choix
et ne change rien au modèle (sortie : `results/rnn/diagnostic_cv_vs_test.txt`).

| Méthode | RMSE CV | Test, tous les cycles (cible plafonnée) | Test, dernier cycle |
|---|---|---|---|
| Ridge, MinMax | 21,66 | 20,82 | 21,89 |
| SVR RBF, ACP 95 % | 18,54 | 16,93 | 18,48 |
| RNN GRU, ensemble 5 graines | 11,55 | 12,90 | 15,08 |

- Mesuré comme la CV, le RNN obtient 12,9 sur le test, proche de sa RMSE CV. Le reste de l'écart
  s'explique en partie par le fait que les moteurs de test s'arrêtent **avant** la panne : il y a peu de
  cycles proches de la panne, justement ceux où le RNN est le plus précis. Il y a aussi un petit
  optimisme normal, puisqu'on garde la meilleure de 24 configurations évaluées sur la même CV (les
  meilleures ne diffèrent que de quelques dixièmes).
- L'écart CV/test est plus grand pour le RNN que pour le SVR parce que la précision du RNN **dépend
  beaucoup de l'endroit dans la vie du moteur** (3,7 près de la panne, 15-16 en milieu de vie). Celle
  du SVR est plus uniforme (RMSE critique 15,1 pour une RMSE globale de 18,5).
- **Le classement Ridge > SVR > RNN (en erreur) est le même quelle que soit la façon de mesurer.**

## 14. Score NASA (métrique ajoutée)

Fonction de score du challenge PHM08 (Saxena et al., 2008, *Damage Propagation Modeling*, éq. 11,
dans le dossier PROJET), avec *d* = RUL prédite − RUL réelle :

$$s = \sum_{i=1}^{n} \begin{cases} e^{-d_i/13} - 1 & d_i < 0 \text{ (prédiction hâtive)} \\ e^{d_i/10} - 1 & d_i \ge 0 \text{ (prédiction tardive)} \end{cases}$$

Plus petit = meilleur. Une prédiction tardive (le moteur tombe en panne avant la date prévue) est plus
pénalisée qu'une prédiction hâtive (maintenance un peu trop tôt). Remarque : l'équation imprimée dans
l'article inverse *a₁* et *a₂* par rapport à son propre texte, qui dit que les prédictions tardives sont
plus pénalisées. On suit le texte, comme le reste de la littérature.

## 15. Limites et pistes

- **Petit jeu de données** (100 moteurs) : les résultats varient selon la graine (RMSE test de 14,4 à
  16,3). C'est pourquoi on rapporte une moyenne sur 5 graines plutôt qu'un seul entraînement chanceux.
- **Hyperparamètres non explorés** : taux d'apprentissage, taille des mini-lots, LSTM bidirectionnel
  (S10). La recherche a été limitée aux paramètres qui comptent le plus et à un temps de calcul
  raisonnable sur CPU.
- **Nombre d'époques du modèle final** : la médiane des époques retenues en validation, obtenue avec
  68 moteurs, est réutilisée avec 100 moteurs. C'est une approximation courante. Une variante serait
  de garder 15 % des moteurs pour l'arrêt précoce aussi dans le modèle final.
- **Plafond de 125** : repris de l'équipe pour la comparabilité. Un plafond différent changerait les
  chiffres pour toutes les méthodes.
- **Test statistique** : les prédictions moteur par moteur sont dans
  `results/rnn/etape3_predictions_test.csv`, prêtes pour l'analyse statistique prévue dans
  `src/analyse.py` (test de Wilcoxon sur les erreurs absolues par moteur, par exemple).
- **Autres jeux** (FD002 à FD004) : plusieurs conditions de vol, il faudrait normaliser par condition
  d'opération avant de former les fenêtres.

## 16. Historique de la démarche (traces)

1. **Lecture de la proposition et du dépôt** : choix de réutiliser chargement, prétraitement, plafond,
   validation et métriques de l'équipe, et de ne rien modifier dans leurs fichiers (configuration
   séparée `config_rnn.py`).
2. **Essai de fonctionnement** du prototype (3 cellules, 1 entraînement chacune), avec affichage de
   l'erreur sur le test pour vérifier que le pipeline marchait de bout en bout. **Aucun choix n'en a été
   tiré** : tous les choix viennent ensuite de la validation croisée.
3. **Correction de méthode** pendant la première exécution complète. Au départ, une fenêtre ne
   commençait qu'au cycle *W*, donc les *W*−1 premiers cycles de chaque moteur n'étaient pas évalués.
   La RMSE CV n'était alors pas calculée sur les mêmes cycles d'une longueur *W* à l'autre, ni sur les
   mêmes que l'équipe. Corrigé (fenêtres complétées, section 4) et tout relancé ; les résultats
   d'avant la correction ont été jetés.
4. **Exécution 1** (étapes 1 et 2) : voir `journal_execution.txt`. Le gagnant de l'étape 2 était à la
   borne de la grille (*W* = 40), d'où l'ajout de l'**étape 2b** (même logique que la recherche fine
   du SVR de l'équipe). L'étape 3 de cette exécution a été arrêtée avant la fin, puisque le choix
   d'hyperparamètres allait changer.
5. **Exécution 2** (étapes 2b, 3 et comparaison) : relit le gagnant de l'étape 2
   (`etape2_choix.json`), et recalcule ce gagnant à l'identique (12,24).
6. **Vérifications** : métriques recalculées indépendamment depuis `RUL_FD001.txt` et les prédictions
   sauvegardées (identiques). Contenu des fenêtres de test vérifié à la main (moteur 1, le plus court,
   avec remplissage ; moteur 49, sans remplissage). Standardisation ajustée sur le train seulement.
   Le jeu de test n'est utilisé qu'à l'étape 3 et dans la comparaison. Le script complet a été rejoué
   en réglages réduits avec toutes les étapes enchaînées.
7. **Diagnostic de l'écart CV / test** (`diagnostic_rnn.py`, section 13), ajouté après avoir constaté
   que l'écart était plus grand pour le RNN que pour le SVR, pour l'expliquer avec des chiffres plutôt
   qu'avec une supposition.

## 17. Reproduire

Avec le reste du projet (le RNN est une ligne de plus dans les résultats de `main.py`) :

```bash
python main.py
```

`RUN["RNN"] = True` dans `config.py` entraîne le modèle final (étape 3, environ 2 min) avec les
hyperparamètres déjà choisis, et ajoute le RNN aux tableaux et aux figures de `main.py`.
`RUN["Recherche RNN"] = True` refait aussi les étapes 1, 2 et 2b (environ 1 h). Le RNN n'est lancé que
pour FD001.

Expérience RNN complète et autonome (avec le tableau comparatif de la section 12) :

```bash
python main_rnn.py
```

Environ 70 min sur un CPU à 2 cœurs pour tout refaire (étapes 1, 2, 2b, 3 et comparaison), moins sur
un ordinateur plus récent. Pour refaire seulement le modèle final et le tableau (environ 7 min), mettre
`"Comparaison cellules"`, `"Recherche grille"` et `"Recherche fine"` à `False` dans `config_rnn.py`.
Les hyperparamètres sont alors relus dans `results/rnn/choix_hyperparametres.json`. Avec les mêmes
graines, les résultats sont reproductibles sur une même machine. Ils peuvent différer légèrement d'un
ordinateur à l'autre (calculs en virgule flottante sur CPU différents).

| Fichier dans `results/rnn/` | Contenu |
|---|---|
| `journal_execution.txt` | copie de tout ce qui s'est affiché dans la console, pour chaque exécution |
| `etape1_cellules.csv`, `etape1_comparaison_cellules.png` | étape 1 |
| `etape2_grille.csv`, `etape2_recherche_grille.png`, `etape2_courbes_apprentissage.png`, `etape2_choix.json` | étape 2 |
| `etape2b_grille.csv`, `etape2b_recherche_grille.png`, `etape2b_courbes_apprentissage.png`, `etape2b_choix.json` | étape 2b |
| `choix_hyperparametres.json` | hyperparamètres retenus et nombre d'époques du modèle final |
| `etape3_test_par_graine.csv`, `etape3_predictions_test.csv` | métriques par graine, prédictions par moteur |
| `predictions_test.png`, `trajectoires_test.png` | figures de l'étape 3 |
| `tableau_final.csv`, `comparaison_methodes.png` | comparaison de toutes les méthodes |
| `diagnostic_cv_vs_test.txt` | sortie de `diagnostic_rnn.py` (section 13) |


