
import config

from optimisation_FD002 import (
    donnees_optimisation,
    evaluer_grilles
)


def confirmer_fd002(X, y, moteurs, recherche=None):

    if recherche is None:

        alphas = config.FINALISTES_RIDGE_FD002
        combinaisons = config.FINALISTES_SVR_FD002

    else:

        ridge, svr = recherche

        # Deux meilleures valeurs de Ridge
        alphas = ridge.head(2)["alpha"].tolist()

        # Trois meilleures combinaisons du SVR
        combinaisons = list(
            svr.head(3)[["C", "gamma", "epsilon"]]
            .itertuples(index=False, name=None)
        )

        # Inclure les paramètres initiaux
        params = {
            nom: p
            for nom, _, p in config.MODELES
        }

        alphas = list(dict.fromkeys(
            alphas + [params["Ridge"]["alpha"]]
        ))

        p = params["SVR"]

        combinaisons = list(dict.fromkeys(
            combinaisons + [
                (p["C"], p["gamma"], p["epsilon"])
            ]
        ))

    print("\n=== Validation complète FD002 (pas=1) ===")

    return evaluer_grilles(
        X,
        y,
        moteurs,
        alphas=alphas,
        combinaisons=combinaisons,
        pas=1
    )


def parametres_confirmes(resultats):

    ridge, svr = resultats

    alpha_initial = next(
        p["alpha"]
        for n, _, p in config.MODELES
        if n == "Ridge"
    )

    meilleur = ridge.iloc[0]

    initial = ridge[
        ridge["alpha"] == alpha_initial
    ]

    # Conserver alpha initial si le gain est négligeable
    if (
        not initial.empty
        and initial.iloc[0]["RMSE CV"]
        - meilleur["RMSE CV"] < 0.001
    ):
        alpha = alpha_initial

    else:
        alpha = float(meilleur["alpha"])

    s = svr.iloc[0]

    return {
        "Ridge": {
            "alpha": alpha
        },
        "SVR": {
            "kernel": "rbf",
            "C": float(s["C"]),
            "gamma": float(s["gamma"]),
            "epsilon": float(s["epsilon"])
        }
    }


if __name__ == "__main__":

    ridge, svr = confirmer_fd002(
        *donnees_optimisation()
    )

    print(ridge.to_string(index=False))
    print(svr.to_string(index=False))
