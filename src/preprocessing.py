# Préparer les variables : sélection des capteurs, standardisation, ACP en option.
# Pas besoin d'imputation : le dataset n'a pas de données manquantes.

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

VARIANCE_SEUIL = 1e-4  # sous ce seuil, un capteur est considéré constant


def clip_rul(y, max_rul):
    # Plafonne la RUL à max_rul (choisi par l'utilisateur, ex. PLAFOND dans config.py).
    # np.minimum marche avec une Series pandas ET un tableau numpy.
    return np.minimum(y, max_rul)


def build_preprocessor(scaler="standard", k=None, pca=None, whiten=False):
    etapes = [VarianceThreshold(VARIANCE_SEUIL)]                                 # capteurs constants
    etapes.append(StandardScaler() if scaler == "standard" else MinMaxScaler())  # Mise a echelle
    if k:
        etapes.append(SelectKBest(f_regression, k=k))                            # k meilleurs capteurs
    if pca:
        etapes.append(PCA(n_components=pca, whiten=whiten))                      # ACP et blanchiment
    return make_pipeline(*etapes)