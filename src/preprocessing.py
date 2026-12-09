# Préparer les variables : sélection des capteurs, standardisation, ACP en option.
# Pas besoin d'imputation : le dataset n'a pas de données manquantes.

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_is_fitted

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


# Normalisation des capteurs par condition de fonctionnement
class NormalisationConditions(BaseEstimator, TransformerMixin):

    def __init__(self, n_conditions=6):
        self.n_conditions = n_conditions

    def fit(self, X, y=None):

        # Identifier les paramètres opérationnels et les capteurs
        self.settings_ = [f"setting_{i}" for i in range(1, 4)]
        self.capteurs_ = [
            c for c in X.columns if c.startswith("sensor_")
        ]

        # Standardiser les paramètres opérationnels
        self.scaler_settings_ = StandardScaler()
        settings = self.scaler_settings_.fit_transform(
            X[self.settings_]
        )

        # Identifier les six conditions de fonctionnement
        self.kmeans_ = KMeans(
            n_clusters=self.n_conditions,
            random_state=42,
            n_init=10
        )

        groupes = self.kmeans_.fit_predict(settings)

        # Apprendre une normalisation pour chaque condition
        self.scalers_ = {}

        for c in np.unique(groupes):
            masque = groupes == c

            self.scalers_[c] = StandardScaler().fit(
                X.loc[masque, self.capteurs_]
            )

        return self

    def transform(self, X):

        check_is_fitted(self, "scalers_")

        resultat = X.copy().astype(float)

        # Identifier la condition de chaque observation
        settings = self.scaler_settings_.transform(
            X[self.settings_]
        )

        groupes = self.kmeans_.predict(settings)

        # Normaliser les capteurs selon leur condition
        for c in np.unique(groupes):
            masque = groupes == c

            resultat.loc[masque, self.capteurs_] = (
                self.scalers_[c].transform(
                    X.loc[masque, self.capteurs_]
                )
            )

        return resultat


# Intégration de la normalisation aux modèles existants
def construire_avec_conditions(
    construire, par_condition=False, **options
):

    modele = construire(**options)

    if par_condition:
        return make_pipeline(
            NormalisationConditions(),
            modele
        )

    return modele
