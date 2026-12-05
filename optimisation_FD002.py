
from itertools import product

import pandas as pd

from config import MODELES, PLAFOND
from src.data import load_data, prepare_RUL
from src.validation import valider


# Chargement des données FD002
train, _ = load_data("FD002")
y_train, _ = prepare_RUL(train, "FD002")

features = [
    c for c in train.columns
    if c not in ("engine_id", "cycle")
]

X = train[features]
moteurs = train["engine_id"]

# Récupération des modèles existants
modeles = {
    nom: construire
    for nom, construire, params in MODELES
}

# Prétraitement retenu
options = {"par_condition": True}

# Validation accélérée : un cycle sur quatre
PAS = 4
N_FOLDS = 5


# ==========================================
# Optimisation de Ridge
# ==========================================

print("\n=== Optimisation Ridge FD002 ===")

resultats_ridge = []

for alpha in [0.1, 1, 10, 100, 1000]:

    params = {"alpha": alpha}

    rmse = valider(
        modeles["Ridge"],
        params,
        options,
        X,
        y_train,
        PLAFOND,
        moteurs,
        pas=PAS,
        n_folds=N_FOLDS
    )

    resultats_ridge.append({
        "alpha": alpha,
        "RMSE CV": rmse
    })

    print(f"alpha = {alpha} | RMSE CV = {rmse:.4f}",
          flush=True)


# ==========================================
# Optimisation du SVR
# ==========================================

print("\n=== Optimisation SVR FD002 ===")

valeurs_C = [3, 12, 48]
valeurs_gamma = [0.01, 0.04, 0.1]
valeurs_epsilon = [5, 9]

combinaisons = list(product(
    valeurs_C,
    valeurs_gamma,
    valeurs_epsilon
))

resultats_svr = []

for i, (C, gamma, epsilon) in enumerate(combinaisons, 1):

    params = {
        "kernel": "rbf",
        "C": C,
        "gamma": gamma,
        "epsilon": epsilon
    }

    print(
        f"\nCombinaison {i}/{len(combinaisons)} : "
        f"C={C}, gamma={gamma}, epsilon={epsilon}",
        flush=True
    )

    rmse = valider(
        modeles["SVR"],
        params,
        options,
        X,
        y_train,
        PLAFOND,
        moteurs,
        pas=PAS,
        n_folds=N_FOLDS
    )

    resultats_svr.append({
        "C": C,
        "gamma": gamma,
        "epsilon": epsilon,
        "RMSE CV": rmse
    })

    print(f"RMSE CV = {rmse:.4f}", flush=True)


# ==========================================
# Classement des résultats
# ==========================================

tableau_ridge = pd.DataFrame(
    resultats_ridge
).sort_values("RMSE CV")

tableau_svr = pd.DataFrame(
    resultats_svr
).sort_values("RMSE CV")

print("\n=== Résultats Ridge ===")
print(tableau_ridge.to_string(index=False))

print("\n=== Résultats SVR ===")
print(tableau_svr.to_string(index=False))

print("\n=== Meilleurs paramètres Ridge ===")
print(tableau_ridge.iloc[0])

print("\n=== Meilleurs paramètres SVR ===")
print(tableau_svr.iloc[0])



