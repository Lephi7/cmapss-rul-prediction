
from itertools import product

import pandas as pd

import config
from src.data import load_data, prepare_RUL
from src.validation import valider


def donnees_optimisation():

    train, _ = load_data("FD002")
    y, _ = prepare_RUL(train, "FD002")

    features = [
        c for c in train.columns
        if c not in ("engine_id", "cycle")
    ]

    return train[features], y, train["engine_id"]


def evaluer_grilles(
    X, y, moteurs, *,
    alphas, combinaisons, pas
):

    modeles = {
        nom: construire
        for nom, construire, _ in config.MODELES
    }

    options = {"par_condition": True}

    ridge = []
    svr = []

    # Optimisation de Ridge
    for alpha in alphas:

        rmse = valider(
            modeles["Ridge"],
            {"alpha": float(alpha)},
            options,
            X,
            y,
            config.PLAFOND,
            moteurs,
            pas=pas,
            n_folds=config.N_FOLDS
        )

        ridge.append({
            "alpha": alpha,
            "RMSE CV": rmse
        })

        print(
            f"Ridge alpha={alpha} : RMSE CV = {rmse:.6f}",
            flush=True
        )

    # Optimisation du SVR
    combinaisons = list(combinaisons)

    for i, (C, gamma, epsilon) in enumerate(combinaisons, 1):

        params = {
            "kernel": "rbf",
            "C": float(C),
            "gamma": float(gamma),
            "epsilon": float(epsilon)
        }

        print(
            f"SVR {i}/{len(combinaisons)} : {params}",
            flush=True
        )

        rmse = valider(
            modeles["SVR"],
            params,
            options,
            X,
            y,
            config.PLAFOND,
            moteurs,
            pas=pas,
            n_folds=config.N_FOLDS
        )

        svr.append({
            "C": C,
            "gamma": gamma,
            "epsilon": epsilon,
            "RMSE CV": rmse
        })

        print(
            f"RMSE CV = {rmse:.6f}",
            flush=True
        )

    tableau_ridge = (
        pd.DataFrame(ridge)
        .sort_values("RMSE CV")
        .reset_index(drop=True)
    )

    tableau_svr = (
        pd.DataFrame(svr)
        .sort_values("RMSE CV")
        .reset_index(drop=True)
    )

    return tableau_ridge, tableau_svr


def optimiser_fd002(X, y, moteurs):

    print(
        f"\n=== Optimisation FD002 (pas={config.PAS_VALIDATION}) ==="
    )

    grille = config.GRILLE_FD002

    return evaluer_grilles(
        X,
        y,
        moteurs,
        alphas=config.ALPHAS_FD002,
        combinaisons=product(
            grille["C"],
            grille["gamma"],
            grille["epsilon"]
        ),
        pas=config.PAS_VALIDATION
    )


if __name__ == "__main__":

    ridge, svr = optimiser_fd002(
        *donnees_optimisation()
    )

    print(ridge.to_string(index=False))
    print(svr.to_string(index=False))
