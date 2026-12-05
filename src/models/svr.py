import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR

from src.preprocessing import build_preprocessor


def build_svr_model(kernel="rbf", C=10, gamma="scale", epsilon=10, degree=3, coef0=0.0, **options):
    # paramètres du SVR nommés ; options (scaler, k, pca, whiten) -> prétraitement
    return make_pipeline(build_preprocessor(**options),
                         SVR(kernel=kernel, C=C, gamma=gamma, epsilon=epsilon,
                             degree=degree, coef0=coef0))

def tune_svr(X, y, moteurs, grille, n_fold=5, pas=1):
    # Test en grille les different parametre, et trouvel la meilleure combianaison. 
    # Appeller une fois par type de noyau
    sous = np.arange(len(X)) % pas == 0
    X, y, moteurs = X[sous], np.asarray(y)[sous], np.asarray(moteurs)[sous]
    
    gs = GridSearchCV(build_svr_model(), grille, cv=GroupKFold(n_splits=n_fold), scoring="neg_root_mean_squared_error", n_jobs=-1)
    # n_jobs c'est pour accelerer le calcul (nb de processeur -> -1 = all)
    # Exemple :
    # GridSearchCV croise 18 parametres : 3 C × 3 gamma × 2 epsilon
    # on coupe les 100 moteurs du train en 5 paquets de 20
    
    gs.fit(X, y, groups=moteurs)
    # 90 entraînements (18 réglages × 5 plis), en notant la RMSE de validation de chacun et choisit meilleur reglage

    meilleurs = {k.replace("svr__", ""): v for k, v in gs.best_params_.items()}
    print(f"{meilleurs}  RMSE validation = {-gs.best_score_:.2f}")

    return meilleurs, gs



    