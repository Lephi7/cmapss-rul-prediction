import matplotlib.pyplot as plt  # noqa: I001
import pandas as pd
 
from config import ENREGISTRER, GRAPH, GRILLES_SVR, MODELES, PLAFOND, RUN, VARIANTES
from src.data import load_data, prepare_RUL
from src.experiences import tester_variantes
from src.models.svr import tune_svr
from src.plot_moteurs import plot_moteurs, plot_predictions, plot_recherche, plot_resultats
from src.preprocessing import clip_rul
 
pd.set_option("display.width", 200)  # affiche toutes les colonnes du tableau
pd.set_option("display.max_columns", None)


def main():
    # data -> train : 100 moteurs, test : 100 moteurs 
    train, test = load_data() # mesures train / test
    y_train, y_test = prepare_RUL(train) # RUL à apprendre / vraies RUL du test

    # on garde tout sauf les id et les cycles pour entrainer le modele
    features = [c for c in train.columns if c not in ("engine_id", "cycle")]

    # visualise data des 3 premiers moteurs et du sensor2 a titre d'exemple
    if GRAPH["moteurs"]:
        plot_moteurs(train, test, enregistrer=ENREGISTRER)
        plt.show()

    
    """
    Dernier cycle de chaque moteur de test, on va predire le dernier cycle cmb de cycle restant on pense 
    On peut se permettre cela, j'ai verif et lisser les donnes empire le resultat,
    ca degrade surrement a cause du retard quand on prend donnes,
    le modele au finale compense en apprenant la tendance de toute et dans nos traitements :
    ε = 10 du SVR ignorent les petites erreurs, et  l'ACP retire une partie du bruit normalement
    """
    test_last = test.groupby("engine_id").last() 

    # données communes à tous les modèles
    donnees = (train, features, y_train, test_last, y_test)

    # modèles et hyperparamètres définis dans config.py : {nom: (construire, params)}
    modeles = {nom: (construire, params) for nom, construire, params in MODELES}

    # Chaque appel teste un modèle avec toutes les variantes de prétraitement (pour comparaison)
    resultats = []

    # Chaque appell teste un modele avec toutes les variantes de pretraitement (pour comparaison)
    if RUN["Régression linéaire"]:
        construire, params = modeles["Régression linéaire"]
        resultats += tester_variantes(
            "Régression linéaire", 
            construire, 
            params, 
            VARIANTES, 
            *donnees
        )

    if RUN["Ridge"]:
        construire, params = modeles["Ridge"]
        resultats += tester_variantes(
            "Ridge", 
            construire, 
            params, 
            VARIANTES, 
            *donnees
        )

    if RUN["Recherche SVR"]:
        # recherche en grille, un noyau à la fois (GroupKFold sur le train, jamais le test)
        y_fit = clip_rul(y_train, PLAFOND)
        noyaux = []
        for noyau, grille in GRILLES_SVR.items():
            print(f"\nRecherche SVR {noyau}")
            meilleurs, recherche = tune_svr(train[features], y_fit, train["engine_id"], grille=grille)
            noyaux.append({"Noyau": noyau, "RMSE val": -recherche.best_score_, "Paramètres": meilleurs})
            if GRAPH["recherche_svr"]:
                plot_recherche(recherche, f"SVR {noyau}", enregistrer=ENREGISTRER)
                plt.show()
 
        tableau_noyaux = pd.DataFrame(noyaux).set_index("Noyau").sort_values("RMSE val")
        print("\nComparaison des noyaux (RMSE de validation) :")
        print(tableau_noyaux.round(2))
        print("-> recopier les paramètres du meilleur noyau dans MODELES (config.py)")

    
    
    if not resultats:
        return  # aucun modèle lancé

    # Tableaux variantes x modèles
    tableau = pd.DataFrame(resultats).drop(columns="y_pred")
    ordre_v = [v[0] for v in VARIANTES]
    ordre_m = tableau["Modèle"].unique()
    for mesure in ("RMSE CV", "RMSE", "MAE"):
        croise = tableau.pivot(index="Variante", columns="Modèle", values=mesure)
        print(f"\n{mesure}")
        print(croise.loc[ordre_v, ordre_m].round(2))

    if GRAPH["resultats"]:
        tableau.index = tableau["Modèle"] + " | " + tableau["Variante"]
        plot_resultats(tableau[["RMSE", "MAE"]].round(2), "Tous les modèles", enregistrer=ENREGISTRER)
        plt.show()

    # Meilleure combinaison choisie par la RMSE de validation (pas par le test)
    meilleur = min(resultats, key=lambda r: r["RMSE CV"])
    print(f"\nMeilleur (validation) : {meilleur['Modèle']} | {meilleur['Variante']} "
          f"-> RMSE test = {meilleur['RMSE']:.2f}")
    if GRAPH["predictions"]:
        plot_predictions(y_test, meilleur["y_pred"], f"{meilleur['Modèle']} | {meilleur['Variante']}",
                         enregistrer=ENREGISTRER)
        plt.show()



if __name__ == "__main__":
    main()