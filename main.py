import matplotlib.pyplot as plt  # noqa: I001
import pandas as pd

from config import DATASET, ENREGISTRER, GRAPH, GRILLES_SVR, GRILLE_MEILLEUR_SVR_FINE, MODELES, PLAFOND, RUN, VARIANTES
from src.data import load_data, prepare_RUL
from src.experiences import tester_variantes
from src.models.svr import tune_svr
from src.plot_moteurs import plot_moteurs, plot_predictions, plot_recherche, plot_resultats
from src.preprocessing import clip_rul
 
pd.set_option("display.width", 200)  # affiche toutes les colonnes du tableau
pd.set_option("display.max_columns", None)


def main():
    # data -> train : 100 moteurs, test : 100 moteurs 
    #train, test = load_data() # mesures train / test
    #y_train, y_test = prepare_RUL(train) # RUL à apprendre / vraies RUL du test
    print(f"\n=== Dataset utilisé : {DATASET} ===")
    train, test = load_data(DATASET)
    y_train, y_test = prepare_RUL(train, DATASET)

    # on garde tout sauf les id et les cycles pour entrainer le modele
    features = [c for c in train.columns if c not in ("engine_id", "cycle")]
    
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


    # Calculs des modeles regression lineaire et ridge (PAS le SVR et MLP ici)
    resultats = []
    for nom, (construire, params) in modeles.items():
        if nom != "SVR" and nom != "MLP" and RUN.get(nom):
            resultats += tester_variantes(nom, construire, params, VARIANTES, *donnees)


    # Recherche du meilleur noyau SVR
    y_fit = clip_rul(y_train, PLAFOND)
    recherche = []
    if RUN.get("Recherche SVR"):
        noyaux = []
        for noyau, grille in GRILLES_SVR.items():
            print(f"\nRecherche SVR {noyau}")
            meilleurs_i, recherche_i = tune_svr(train[features], y_fit, train["engine_id"], grille=grille)
            recherche.append(recherche_i)
            noyaux.append({"Noyau": noyau, "RMSE val": -recherche_i.best_score_, "Paramètres": meilleurs_i})
        tableau_noyaux = pd.DataFrame(noyaux).set_index("Noyau").sort_values("RMSE val")
        print("\nComparaison des noyaux (RMSE de validation) :")
        print(tableau_noyaux.round(2))

    # Recherche fine sur le meilleur SVR
    recherche_fine = None
    if RUN.get("Recherche fine SVR"):
        print("\nRecherche fine SVR")
        meilleurs_fin, recherche_fine = tune_svr(train[features], y_fit, train["engine_id"], grille=GRILLE_MEILLEUR_SVR_FINE)
        construire, _ = modeles["SVR"]
        modeles["SVR"] = (construire, meilleurs_fin)

    # SVR avec les paramètres trouvés
    if RUN.get("SVR"):
        construire, params = modeles["SVR"]
        resultats += tester_variantes("SVR", construire, params, VARIANTES, *donnees)


    # Affiche resultats dans terminal
    if resultats:
        tableau = pd.DataFrame(resultats).drop(columns="y_pred")
        ordre_v = [v[0] for v in VARIANTES]
        ordre_m = tableau["Modèle"].unique()
        for mesure in ("RMSE CV", "RMSE", "MAE", "RMSE plafonnée", "RMSE critique"):
            croise = tableau.pivot(index="Variante", columns="Modèle", values=mesure)
            print(f"\n{mesure}")
            print(croise.loc[ordre_v, ordre_m].round(2))
        # Meilleur de chaque famille de méthode (choisi par la CV, pas le test)
        FAMILLES = {"Linéaire": ["Régression linéaire", "Ridge"], "SVR": ["SVR"], "MLP": ["MLP"]}
        meilleurs_famille = {}
        for famille, noms in FAMILLES.items():
            candidats = [r for r in resultats if r["Modèle"] in noms]
            if candidats:
                meilleurs_famille[famille] = min(candidats, key=lambda r: r["RMSE CV"])
        print("\nMeilleur de chaque famille (validation) :")
        for famille, r in meilleurs_famille.items():
            print(f"  {famille:8s} : {r['Modèle']} | {r['Variante']} "
                  f"-> RMSE = {r['RMSE']:.2f}, MAE = {r['MAE']:.2f}, "
                  f"RMSE plafonnée = {r['RMSE plafonnée']:.2f}, RMSE critique = {r['RMSE critique']:.2f}")


    # Affiche les graphs a la fin
    if GRAPH["moteurs"]:
        plot_moteurs(train, test, enregistrer=ENREGISTRER)
    if GRAPH["resultats"] and resultats:
        tableau.index = tableau["Modèle"] + " | " + tableau["Variante"]
        plot_resultats(tableau[["RMSE", "MAE"]].round(2), "Tous les modèles", enregistrer=ENREGISTRER)
    if GRAPH["recherche_svr"] and recherche:
        for noyau, rech in zip(GRILLES_SVR, recherche):
            plot_recherche(rech, f"SVR {noyau}", enregistrer=ENREGISTRER)
    if GRAPH["predictions"]:
        for famille, r in meilleurs_famille.items():
            plot_predictions(y_test, r["y_pred"], f"{famille} : {r['Modèle']} | {r['Variante']}", enregistrer=ENREGISTRER)
    if GRAPH["recherche_svr"] and recherche_fine is not None:
        plot_recherche(recherche_fine, "SVR RBF (fine)", enregistrer=ENREGISTRER)

    plt.show()



if __name__ == "__main__":
    main()