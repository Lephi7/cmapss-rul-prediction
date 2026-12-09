# cmapss-rul-prediction
Prédiction de la durée de vie restante de moteurs d’avion sur NASA C-MAPSS : comparaison entre régression linéaire, SVR et perceptron multicouche.


## Installation

Depuis la racine du projet, crée et active un environnement Python,
puis installe les dépendances listées dans [requirements.txt](requirements.txt).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## main.py

![alt text](results/figures/resultats_regression_lineaire.png)

![alt text](results/figures/predictions_regression_lineaire.png)

![alt text](results/figures/recherche_svr_linéaire.png)

![alt text](results/figures/recherche_svr_poly.png)

![alt text](results/figures/recherche_svr_rbf.png.png)

![alt text](results/figures/recherche_svr_sigmoïde.png)

![alt text](results/figures/recherche_svr_rbf_(fine).png)


![alt text](results/figures/visualisation_FD001.png)


## Regression lineaire

1. load data
2. pretraitement -> standardiser (retirer capteurs constant)
    3.1 Reference
    3.2 Plafonne a 125
    3.3 MinMax
    3.4 KBest
    3.5 ACP 95%
    3.6 ACP 95% + Blanchissement

3. Regression lineaire + Ridge sur data

4. Régression à vecteurs de soutien (SVR) avec noyau
    4.1 SVR a noyau RBF
        4.1.1 Reference
        4.1.2 ACP 95%
        4.1.3 ACP 95% + blanchissement
    4.2 SVR a noyau linéaire
        4.2.1 Reference
        4.2.2 ACP 95%
        4.2.3 ACP 95% + blanchissement
    4.3 SVR a noyau polynomial
        4.3.1 Reference
        4.3.2 ACP 95%
        4.3.3 ACP 95% + blanchissement
    4.4 SVR a noyau sigmoide
        4.4.1 Reference
        4.4.2 ACP 95%
        4.4.3 ACP 95% blanchissement



## Discusion :
- lisser les capteurs avec une moyenne mobile sur quelques cycles, parce qu'ils sont bruités ?
- analyse stat ?
- MLP = reseau neurone decomment les truc dans config pour plug and play si local
- Faire TD002 ? Juste un dataset plus difficile

## Réseau récurrent (RNN / LSTM / GRU) — `main_rnn.py`

Démarche complète, justification des choix et résultats : [doc/rnn_demarche.md](doc/rnn_demarche.md)

```bash
python main.py              # le RNN est inclus : RUN["RNN"] = True dans config.py (FD001, ~2 min de plus)
python main_rnn.py          # expérience RNN complète et autonome (~70 min sur un CPU à 2 coeurs, voir config_rnn.py)
```

Dans `main.py`, le RNN ajoute ses lignes (« RNN GRU ») aux tableaux de métriques, à la figure « Tous les modèles » et aux graphiques RUL prédite vs réelle (`results/figures/FD001/predictions_rnn.png`). Il utilise les hyperparamètres déjà choisis (`results/rnn/choix_hyperparametres.json`) ; `RUN["Recherche RNN"] = True` refait toute la recherche (lent). PyTorch n'est nécessaire que si le RNN est activé.

Résultat sur les 100 moteurs de test (détails et analyse dans la démarche) :

| Méthode | RMSE CV | RMSE test | RMSE plafonnée | RMSE critique |
|---|---|---|---|---|
| Ridge, MinMax | 21,66 | 21,89 | 20,80 | 23,97 |
| SVR RBF, ACP 95 % | 18,54 | 18,48 | 17,67 | 15,14 |
| RNN GRU (W = 50), moyenne 5 graines | 11,55 | 15,41 ± 0,87 | 13,91 | 3,96 |

- Réglages : [config_rnn.py](config_rnn.py) (étapes à lancer, hyperparamètres, grille). Le plafond de RUL (125) et le nombre de plis (5) viennent de `config.py`, comme pour les autres méthodes.
- Code : `src/sequences.py` (fenêtres de cycles), `src/models/rnn.py` (réseau + entraînement PyTorch), `src/experiences_rnn.py` (validation croisée, métriques), `src/plot_rnn.py` (figures).
- Sorties : `results/rnn/` (figures, tableaux CSV, `journal_execution.txt` = tout ce qui s'affiche dans la console).
- `diagnostic_rnn.py` : explique l'écart entre RMSE CV et RMSE test (section 13 de la démarche).
- Réutilise le code de l'équipe : `load_data`, `prepare_RUL`, `build_preprocessor`, `clip_rul`, `tester_variantes`, `plot_predictions`, `plot_resultats`.

Étapes :
1. RNN simple vs LSTM vs GRU (validation croisée GroupKFold par moteur, mêmes hyperparamètres)
2. Recherche en grille des hyperparamètres de la meilleure cellule (longueur de fenêtre, taille cachée, nombre de couches)
   puis recherche fine autour du gagnant (longueur de fenêtre, dropout)
3. Modèle final entraîné sur les 100 moteurs (5 graines), évalué une seule fois sur le test
4. Tableau comparatif avec la régression linéaire / Ridge / SVR (relancés avec le code de `main.py`)

![Comparaison des méthodes](results/rnn/comparaison_methodes.png)

![Prédictions RNN](results/rnn/predictions_test.png)

![Trajectoires RNN](results/rnn/trajectoires_test.png)
