import numpy as np

from config import PLAFOND, N_FOLDS
from src.evaluation import evaluate
from src.preprocessing import clip_rul
from src.validation import valider


def tester_variantes(nom_modele, construire, params, variantes, train, features, y_train, test_last, y_test):
    print(f"\n=== {nom_modele} ===")
    resultats = []
    for nom_variante, options, plafond in variantes:
        # validation croisee sur le TRAIN, pour choisir meilleur modele+variante
        rmse_cv = valider(construire, params, options, train[features],
                  y_train, plafond, train['engine_id'],
                  n_folds=N_FOLDS)

        # entrainement sur TRAIN, plafond avant le fit : apprend -> moteur bon = 125 
        y_fit = clip_rul(y_train, plafond) if plafond else y_train
        model = construire(**params, **options)
        model.fit(train[features], y_fit)

        # Predire
        y_pred = model.predict(test_last[features])
        rmse, mae = evaluate(y_test, y_pred, f"{nom_modele} | {nom_variante}")

        # RMSE contre la RUL de test plafonnee (comparable a la litterature)
        y_pred = np.asarray(y_pred).ravel()
        y_vrai = np.asarray(y_test).ravel()      
        y_cap = np.minimum(y_vrai, PLAFOND)
        rmse_cap = np.sqrt(np.mean((y_cap - y_pred) ** 2))

        # RMSE zone critique : moteurs a moins de 50 cycles de la panne (securite/ critique)
        critique = y_vrai < 50  # check l'erreur pour les donnees de test avec moins de 50 cycles restant
        
        rmse_crit = (
            np.sqrt(np.mean((y_vrai[critique] - y_pred[critique]) ** 2))
            if critique.any() else np.nan
        )

        resultats.append({"Modèle": nom_modele, "Variante": nom_variante,
                          "RMSE CV": rmse_cv, "RMSE": rmse, "MAE": mae,
                          "RMSE plafonnée": rmse_cap, "RMSE critique": rmse_crit,
                          "y_pred": y_pred})

    return resultats