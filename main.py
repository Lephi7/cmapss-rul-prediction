
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import config

from comparaison_FD002 import (
    comparer_fd002,
    sauvegarder_recherches,
    graphiques_optimisation
)

from optimisation_FD002 import optimiser_fd002

from validation_finale_FD002 import (
    confirmer_fd002,
    parametres_confirmes
)

from src.data import load_data, prepare_RUL
from src.experiences import tester_variantes
from src.models.svr import tune_svr
from src.preprocessing import clip_rul

from src.plot_moteurs import (
    plot_moteurs,
    plot_predictions,
    plot_recherche,
    plot_resultats
)


pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

RESULTS = (
    Path(__file__).resolve().parent
    / "results" / "figures"
)


# ==========================================
# Exécution pour un dataset
# ==========================================

def executer_dataset(
    dataset, run, *,
    enregistrer,
    graphiques
):

    print(f"\n=== Dataset utilisé : {dataset} ===", flush=True)

    # Chargement des données
    train, test = load_data(dataset)
    y_train, y_test = prepare_RUL(train, dataset)

    features = [
        c for c in train.columns
        if c not in ("engine_id", "cycle")
    ]

    test_last = (
        test.sort_values(["engine_id", "cycle"])
        .groupby("engine_id").last()
    )

    # Associer les RUL aux bons moteurs
    y_test = y_test.loc[test_last.index]

    donnees = (
        train, features, y_train,
        test_last, y_test
    )

    X = train[features]
    moteurs = train["engine_id"]

    variantes = config.variantes_pour(dataset)

    modeles = {
        nom: (construire, dict(params))
        for nom, construire, params in config.MODELES
    }

    recherche_fd002 = None
    finale_fd002 = None

    recherche = []
    recherche_fine = None

    y_fit = clip_rul(y_train, config.PLAFOND)

    # ======================================
    # Recherche historique des noyaux SVR
    # ======================================

    if run.get("Recherche SVR"):

        for noyau, grille in config.GRILLES_SVR.items():

            params, gs = tune_svr(
                X, y_fit, moteurs,
                grille=grille,
                n_fold=config.N_FOLDS
            )

            recherche.append((noyau, params, gs))

        tableau = pd.DataFrame([
            {
                "Noyau": n,
                "RMSE val": -g.best_score_,
                "Paramètres": p
            }
            for n, p, g in recherche
        ]).sort_values("RMSE val")

        print(tableau.to_string(index=False))

        _, params, _ = min(
            recherche,
            key=lambda r: -r[2].best_score_
        )

        modeles["SVR"] = (
            modeles["SVR"][0],
            params
        )

    # Recherche fine SVR
    if run.get("Recherche fine SVR"):

        params, recherche_fine = tune_svr(
            X, y_fit, moteurs,
            grille=config.GRILLE_MEILLEUR_SVR_FINE,
            n_fold=config.N_FOLDS
        )

        modeles["SVR"] = (
            modeles["SVR"][0],
            params
        )

    # ======================================
    # Optimisation spécifique à FD002
    # ======================================

    if dataset == "FD002":

        if run.get("Optimisation FD002"):

            recherche_fd002 = optimiser_fd002(
                X, y_train, moteurs
            )

        if run.get("Validation finale FD002"):

            finale_fd002 = confirmer_fd002(
                X, y_train, moteurs,
                recherche_fd002
            )

            params_finaux = parametres_confirmes(
                finale_fd002
            )

            for nom, params in params_finaux.items():

                modeles[nom] = (
                    modeles[nom][0],
                    params
                )

                print(f"Paramètres retenus {nom} : {params}")

        if enregistrer:

            sauvegarder_recherches(
                recherche_fd002,
                finale_fd002
            )

    # ======================================
    # Entraînement des modèles
    # ======================================

    resultats = []

    for nom, (construire, params) in modeles.items():

        if run.get(nom):

            resultats += tester_variantes(
                nom,
                construire,
                params,
                variantes,
                *donnees
            )

    # ======================================
    # Réseau récurrent (GRU) : FD001 seulement
    # ======================================

    if run.get("RNN") or run.get("Recherche RNN"):

        if dataset == "FD001":

            # Import ici : PyTorch n'est requis que si le RNN est activé
            from main_rnn import executer_rnn

            resultats += executer_rnn(
                train, y_train, test, y_test,
                recherche=run.get("Recherche RNN", False),
                enregistrer=enregistrer
            )

        else:

            print(f"\nRNN : FD001 seulement pour l'instant ({dataset} ignoré).")

    # ======================================
    # Analyse des résultats
    # ======================================

    table = pd.DataFrame(resultats).drop(
        columns="y_pred",
        errors="ignore"
    )

    meilleurs = {}

    if resultats:

        for mesure in (
            "RMSE CV",
            "RMSE",
            "MAE",
            "RMSE plafonnée",
            "RMSE critique"
        ):

            croise = table.pivot(
                index="Variante",
                columns="Modèle",
                values=mesure
            )

            print(f"\n{mesure}")

            # Variantes de prétraitement, puis celles du RNN
            ordre = [v[0] for v in variantes]
            ordre += [v for v in croise.index if v not in ordre]

            print(croise.reindex(ordre).round(2))

        familles = {
            "Linéaire": ["Régression linéaire", "Ridge"],
            "SVR": ["SVR"],
            "MLP": ["MLP"],
            "RNN": ["RNN GRU"]
        }

        for famille, noms in familles.items():

            # Le RNN a une ligne « moyenne des graines » sans prédiction unique : on l'écarte ici
            candidats = [
                r for r in resultats
                if r["Modèle"] in noms and r.get("y_pred") is not None
            ]

            if candidats:

                meilleurs[famille] = min(
                    candidats,
                    key=lambda r: r["RMSE CV"]
                )

        print("\nMeilleur de chaque famille (validation) :")

        for famille, r in meilleurs.items():

            print(
                f"{famille} : "
                f"{r['Modèle']} | {r['Variante']} "
                f"-> RMSE = {r['RMSE']:.2f}, "
                f"MAE = {r['MAE']:.2f}, "
                f"RMSE plafonnée = {r['RMSE plafonnée']:.2f}, "
                f"RMSE critique = {r['RMSE critique']:.2f}"
            )

        # Sauvegarder les métriques calculées
        if enregistrer:

            dossier = RESULTS / dataset
            dossier.mkdir(parents=True, exist_ok=True)

            table.to_csv(
                dossier / f"metriques_{dataset}.csv",
                index=False,
                encoding="utf-8-sig"
            )

    # ======================================
    # Génération des graphiques
    # ======================================

    kwargs = {
        "enregistrer": enregistrer,
        "dataset": dataset
    }

    if graphiques.get("moteurs"):

        plot_moteurs(train, test, **kwargs)

    if graphiques.get("resultats") and resultats:

        t = table.copy()

        t.index = t["Modèle"] + " | " + t["Variante"]

        plot_resultats(
            t[["RMSE", "MAE"]],
            "Tous les modèles",
            **kwargs
        )

    if graphiques.get("predictions"):

        for famille, r in meilleurs.items():

            plot_predictions(
                y_test,
                r["y_pred"],
                f"{famille} : {r['Modèle']} | {r['Variante']}",
                **kwargs
            )

    if graphiques.get("recherche_svr"):

        for noyau, _, gs in recherche:

            plot_recherche(
                gs,
                f"SVR {noyau}",
                **kwargs
            )

        if recherche_fine is not None:

            plot_recherche(
                recherche_fine,
                "SVR RBF (fine)",
                **kwargs
            )

    return table, recherche_fd002, finale_fd002


# ==========================================
# Programme principal
# ==========================================

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Maintenance prédictive C-MAPSS"
    )

    parser.add_argument(
        "--dataset",
        choices=["FD001", "FD002", "FD003", "FD004"],
        help="Exécuter un seul dataset"
    )

    parser.add_argument(
        "--complet",
        action="store_true",
        help="Inclure l'optimisation et la validation FD002"
    )

    parser.add_argument(
        "--sans-affichage",
        action="store_true",
        help="Ne pas ouvrir les fenêtres graphiques"
    )

    args = parser.parse_args(argv)

    if args.complet and args.dataset:

        parser.error(
            "--complet et --dataset sont incompatibles."
        )

    run = dict(config.RUN)

    if args.complet:

        run.update({
            "Comparaison FD001-FD002": True,
            "Optimisation FD002": True,
            "Validation finale FD002": True,
            "Régression linéaire": True,
            "Ridge": True,
            "SVR": True
        })

    comparer = (
        run.get("Comparaison FD001-FD002", False)
        and args.dataset is None
    )

    if comparer:

        datasets = ["FD001", "FD002"]

    else:

        datasets = [args.dataset or config.DATASET]

    tables = {}

    recherche = None
    finale = None

    # Exécution des datasets sélectionnés
    for dataset in datasets:

        options = dict(run)

        # Ne pas répéter la recherche historique sur FD002
        if dataset == "FD002" and comparer:

            options.update({
                "Recherche SVR": False,
                "Recherche fine SVR": False
            })

        tables[dataset], r, f = executer_dataset(
            dataset,
            options,
            enregistrer=config.ENREGISTRER,
            graphiques=config.GRAPH
        )

        if dataset == "FD002":

            recherche = r
            finale = f

    # Comparaison automatique
    if comparer and not (
        tables["FD001"].empty or tables["FD002"].empty
    ):

        comparer_fd002(
            tables["FD001"],
            tables["FD002"],
            recherche=recherche,
            finale=finale,
            enregistrer=config.ENREGISTRER
        )

    elif recherche is not None:

        graphiques_optimisation(
            recherche,
            enregistrer=config.ENREGISTRER
        )

    if args.sans_affichage:

        plt.close("all")

    else:

        plt.show()


if __name__ == "__main__":
    main()
