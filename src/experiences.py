from src.evaluation import evaluate
from src.preprocessing import clip_rul
from src.validation import valider


def tester_variantes(nom_modele, construire, params, variantes, train, features, y_train, test_last, y_test):
    print(f"\n=== {nom_modele} ===")
    resultats = []
    for nom_variante, options, plafond in variantes:
        # validation croisee sur le TRAIN, pour choisir meilleur modele+variante
        rmse_cv = valider(construire, params, options, train[features],
                            y_train, plafond, train['engine_id'])

        # entrainement sur TRAIN, plafond avant le fit : apprend -> moteur bon = 125 
        y_fit = clip_rul(y_train, plafond) if plafond else y_train
        model = construire(**params, **options)
        model.fit(train[features], y_fit)

        # Predire
        y_pred = model.predict(test_last[features])
        rmse, mae = evaluate(y_test, y_pred, f"{nom_modele} | {nom_variante}")
        resultats.append({"Model": nom_modele, "Variante": nom_variante,
                          "RSME_CV": rmse_cv, "RMSE": rmse, "MAE": mae,
                          "y_pred": y_pred})

    return resultats