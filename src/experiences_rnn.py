# Validation croisée et évaluation du réseau récurrent.
#
# Même protocole que la régression linéaire et le SVR (src/validation.py, src/experiences.py) :
#   - GroupKFold par moteur : un moteur est soit en entraînement, soit en validation, jamais les deux.
#   - RMSE CV : toutes les fenêtres des moteurs de validation, cible plafonnée à 125.
#   - Test : une prédiction par moteur de test (fin de son observation), mêmes métriques.
#
# Particularité du réseau : l'arrêt précoce a besoin de SES PROPRES moteurs de validation.
# Dans chaque pli, on retire donc 15 % des moteurs d'entraînement pour l'arrêt précoce :
#
#   100 moteurs train ─┬─ 20 moteurs : validation du pli (sert UNIQUEMENT à la RMSE CV)
#                      └─ 80 moteurs ─┬─ 68 : correction des poids (fit)
#                                     └─ 12 : arrêt précoce (choix de l'époque)
#
# Ainsi la RMSE CV est mesurée sur des moteurs qui n'ont servi à aucune décision d'entraînement.

import numpy as np
from sklearn.model_selection import GroupKFold

from src.models.rnn import entrainer, predire
from src.sequences import ajuster_pretraitement, fenetres_entrainement


def separer_arret(moteurs, fraction, graine):
    # Tire au hasard une fraction des moteurs pour l'arrêt précoce
    rng = np.random.default_rng(graine)
    moteurs = np.unique(moteurs)
    n_arret = max(1, int(round(fraction * len(moteurs))))
    arret = rng.choice(moteurs, size=n_arret, replace=False)
    return np.setdiff1d(moteurs, arret), arret


def valider_rnn(train, y_train, features, params, entrainement, plafond, n_folds,
                fraction_arret, graine=0):
    """RMSE de validation croisée (GroupKFold par moteur) pour un jeu d'hyperparamètres.

    params : cellule, longueur, taille_cachee, n_couches, dropout, lr
    Retourne (rmse moyenne, rmse par pli, meilleure époque par pli, historiques)
    """
    params = dict(params)
    longueur = params.pop("longueur")
    moteurs_train = train["engine_id"].to_numpy()

    rmses, epoques, historiques = [], [], []
    plis = GroupKFold(n_splits=n_folds).split(train, groups=moteurs_train)
    for i_pli, (i_app, i_val) in enumerate(plis):
        moteurs_app = np.unique(moteurs_train[i_app])
        moteurs_val = np.unique(moteurs_train[i_val])
        moteurs_fit, moteurs_arret = separer_arret(moteurs_app, fraction_arret, graine + i_pli)

        # Prétraitement ajusté sur les moteurs d'apprentissage du pli seulement
        prep = ajuster_pretraitement(train.iloc[i_app], features)
        X, y, g = fenetres_entrainement(train, y_train, features, prep, longueur, plafond)

        fit, arret, val = (np.isin(g, m) for m in (moteurs_fit, moteurs_arret, moteurs_val))
        modele, hist = entrainer(X[fit], y[fit], X[arret], y[arret], plafond,
                                 graine=graine, **params, **entrainement)

        y_pred = predire(modele, X[val], plafond)
        rmses.append(float(np.sqrt(np.mean((y[val] - y_pred) ** 2))))   # y déjà plafonné à 125
        epoques.append(hist["meilleure_epoque"])
        historiques.append(hist)

    return float(np.mean(rmses)), rmses, epoques, historiques


def score_nasa(y_vrai, y_pred):
    # Fonction de score asymétrique du challenge PHM08 (Saxena et al. 2008, « Damage Propagation
    # Modeling », éq. 11, dans PROJET/). d = RUL prédite - RUL réelle.
    #   d < 0 (prédiction hâtive, moteur retiré trop tôt) : exp(-d/13) - 1
    #   d > 0 (prédiction tardive, panne possible avant la maintenance) : exp(d/10) - 1
    # Le texte de l'article dit que les prédictions tardives sont plus pénalisées ; l'équation imprimée
    # inverse a1 et a2 (coquille connue). On suit le texte, comme le reste de la littérature.
    # Plus petit = meilleur. Somme sur les 100 moteurs de test.
    d = np.asarray(y_pred) - np.asarray(y_vrai)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def metriques(y_vrai, y_pred, plafond):
    # Mêmes métriques que src/experiences.py (calculées de la même façon), + score NASA
    y_vrai = np.asarray(y_vrai, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    critique = y_vrai < 50                     # moteurs à moins de 50 cycles de la panne
    return {
        "RMSE": float(np.sqrt(np.mean((y_vrai - y_pred) ** 2))),
        "MAE": float(np.mean(np.abs(y_vrai - y_pred))),
        "RMSE plafonnée": float(np.sqrt(np.mean((np.minimum(y_vrai, plafond) - y_pred) ** 2))),
        "RMSE critique": float(np.sqrt(np.mean((y_vrai[critique] - y_pred[critique]) ** 2))),
        "Score NASA": score_nasa(y_vrai, y_pred),
    }
