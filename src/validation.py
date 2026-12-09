import numpy as np
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold

from src.preprocessing import clip_rul


def valider(construire, params, options, X, y, plafond, moteurs, pas=1, n_folds=5):
    from config import PLAFOND
    # RSME, validation croisee sur le train pour choisir meilleur modele+variante_de_pretraimtement
    sous = np.arange(len(X)) % pas == 0; # On peut choisir 1 ligne de donne sur (pas) lignes ex : 1 pour 4, diminue le jeu
    X, y, moteurs = X[sous], np.asarray(y)[sous], np.asarray(moteurs)[sous]

    erreurs = []
    
    # GroupKFold, les moteurs peuvent etre sois pour l'entrainement ou la validation
    for i_fit, i_val in GroupKFold(n_splits=n_folds).split(X, y, moteurs):
        y_fit = clip_rul(y[i_fit], plafond) if plafond else y[i_fit]
        model = construire(**params, **options)
        model.fit(X.iloc[i_fit], y_fit)
        y_pred = model.predict(X.iloc[i_val])
        # meme cible pour toutes les variante, on plafonne
        erreurs.append(root_mean_squared_error(clip_rul(y[i_val], PLAFOND), y_pred))
    
    return np.mean(erreurs) #RSME