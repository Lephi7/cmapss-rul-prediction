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
# Confirmation avec tous les cycles
# ==========================================

print("\n=== Validation complète Ridge ===")

for alpha in [10, 100]:

    rmse = valider(
        modeles["Ridge"],
        {"alpha": alpha},
        options,
        X,
        y_train,
        PLAFOND,
        moteurs,
        pas=1,
        n_folds=5
    )

    print(
        f"alpha = {alpha} | RMSE CV = {rmse:.6f}",
        flush=True
    )


print("\n=== Validation complète SVR ===")

meilleures_combinaisons = [
    (12, 0.04, 9),
    (48, 0.04, 9),
    (48, 0.01, 9)
]

resultats_finaux = []

for C, gamma, epsilon in meilleures_combinaisons:

    params = {
        "kernel": "rbf",
        "C": C,
        "gamma": gamma,
        "epsilon": epsilon
    }

    print(
        f"\nC={C}, gamma={gamma}, epsilon={epsilon}",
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
        pas=1,
        n_folds=5
    )

    resultats_finaux.append({
        "C": C,
        "gamma": gamma,
        "epsilon": epsilon,
        "RMSE CV": rmse
    })

    print(f"RMSE CV = {rmse:.6f}", flush=True)


print("\n=== Classement final SVR ===")

print(
    pd.DataFrame(resultats_finaux)
    .sort_values("RMSE CV")
    .to_string(index=False)
)