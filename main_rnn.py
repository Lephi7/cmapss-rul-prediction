"""
Réseau de neurones récurrent (RNN / LSTM / GRU) pour prédire la RUL — C-MAPSS FD001.

Lancer depuis la racine du projet :   python main_rnn.py   (expérience RNN complète, autonome)
Le RNN est aussi lancé par main.py (RUN["RNN"] dans config.py) : modèle final + tous les résultats.
Réglages : config_rnn.py.  Démarche détaillée et résultats : doc/rnn_demarche.md

Déroulement (chaque étape peut être activée/désactivée dans config_rnn.RUN) :
  Étape 1  Comparer les 3 types de cellules récurrentes vues en classe (S10) avec les mêmes
           hyperparamètres de départ, par validation croisée GroupKFold (5 plis, par moteur).
  Étape 2  Petite recherche en grille des hyperparamètres de la meilleure cellule (même validation).
  Étape 2b Recherche fine autour du gagnant de l'étape 2 (comme la « recherche fine SVR » de l'équipe).
  Étape 3  Entraîner le modèle retenu sur les 100 moteurs d'entraînement (5 graines),
           puis l'évaluer UNE SEULE FOIS sur les 100 moteurs de test.
  Bonus    Refaire la régression linéaire / Ridge / SVR avec le code de l'équipe pour mettre
           toutes les méthodes dans un même tableau, avec les mêmes métriques.

Règle suivie partout : le jeu de test ne sert à AUCUN choix (ni cellule, ni hyperparamètre,
ni nombre d'époques). Tous les choix sont faits sur la validation croisée du jeu d'entraînement.
"""

import itertools
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config_rnn as cfg
from src.data import load_data, prepare_RUL
from src.experiences_rnn import metriques, valider_rnn
from src.models.rnn import entrainer, predire
from src.plot_moteurs import plot_predictions, plot_resultats
from src.plot_rnn import (FIG_DIR, enregistrer_fig, plot_comparaison_cellules,
                          plot_courbes_apprentissage, plot_recherche_grille, plot_trajectoires)
from src.sequences import (ajuster_pretraitement, colonnes_mesures, derniere_fenetre,
                           fenetres_entrainement, toutes_fenetres_moteur)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
CHOIX = FIG_DIR / "choix_hyperparametres.json"   # garde la trace des choix entre les étapes


class Journal:
    # Écrit tout ce qui est affiché dans la console AUSSI dans results/rnn/journal_execution.txt
    encoding = "utf-8"

    def __init__(self, chemin):
        chemin.parent.mkdir(parents=True, exist_ok=True)
        self.fichier = open(chemin, "a", encoding="utf-8")   # "a" : on garde les exécutions précédentes
        self.console = sys.stdout

    def write(self, texte):
        self.console.write(texte)
        self.fichier.write(texte)
        self.fichier.flush()

    def flush(self):
        self.console.flush()

    def isatty(self):
        return False


def etape_1_cellules(train, y_train, features):
    print("\n" + "=" * 70 + "\nÉTAPE 1 · Comparaison des cellules récurrentes (validation croisée)\n" + "=" * 70)
    print(f"Hyperparamètres communs : {cfg.BASE}")
    lignes = []
    for cellule in cfg.CELLULES:
        t0 = time.time()
        rmse, plis, epoques, _ = valider_rnn(
            train, y_train, features, {"cellule": cellule, **cfg.BASE}, cfg.ENTRAINEMENT,
            cfg.PLAFOND, cfg.N_FOLDS, cfg.FRACTION_ARRET, cfg.GRAINE)
        print(f"  {cellule:5s} RMSE CV = {rmse:6.2f} ± {np.std(plis):.2f}   "
              f"plis = {np.round(plis, 2)}   époques retenues = {epoques}   ({time.time() - t0:.0f} s)")
        lignes.append({"Cellule": cellule, "RMSE CV": rmse, "Écart-type plis": float(np.std(plis)),
                       "RMSE plis": [round(p, 3) for p in plis], "Époques retenues": epoques})
    tableau = pd.DataFrame(lignes).set_index("Cellule")
    gagnante = tableau["RMSE CV"].idxmin()
    print(f"\n-> Cellule retenue pour l'étape 2 : {gagnante}")
    if cfg.ENREGISTRER:
        tableau.to_csv(FIG_DIR / "etape1_cellules.csv")
        enregistrer_fig(plot_comparaison_cellules(tableau), "etape1_comparaison_cellules.png")
    return gagnante


def recherche_grille(train, y_train, features, base, grille, titre, prefixe):
    """Validation croisée de chaque combinaison de `grille` (les autres réglages = `base`).

    Utilisée pour l'étape 2 (grille large) et l'étape 2b (recherche fine autour du gagnant).
    Retourne le choix retenu : hyperparamètres, RMSE CV et nombre d'époques pour le modèle final.
    """
    print("\n" + "=" * 70 + f"\n{titre}\n" + "=" * 70)
    print(f"Réglages fixes : { {k: v for k, v in base.items() if k not in grille} }")
    noms = list(grille)
    combinaisons = [dict(zip(noms, v)) for v in itertools.product(*grille.values())]
    lignes, historiques = [], []
    for i, combo in enumerate(combinaisons, 1):
        params = {**base, **combo}
        t0 = time.time()
        rmse, plis, epoques, hist = valider_rnn(
            train, y_train, features, params, cfg.ENTRAINEMENT,
            cfg.PLAFOND, cfg.N_FOLDS, cfg.FRACTION_ARRET, cfg.GRAINE)
        print(f"  [{i:2d}/{len(combinaisons)}] {combo}  RMSE CV = {rmse:6.2f} ± {np.std(plis):.2f}"
              f"   époques = {epoques}   ({time.time() - t0:.0f} s)")
        lignes.append({**combo, "RMSE CV": rmse, "Écart-type plis": np.std(plis),
                       "Époques retenues": epoques})
        historiques.append(hist)

    essais = pd.DataFrame(lignes)
    i_best = int(essais["RMSE CV"].idxmin())
    meilleur = {**base, **combinaisons[i_best]}
    epoques = essais.loc[i_best, "Époques retenues"]
    choix = {"params": meilleur, "rmse_cv": float(essais.loc[i_best, "RMSE CV"]),
             "ecart_type_plis": float(essais.loc[i_best, "Écart-type plis"]),
             "epoques_plis": [int(e) for e in epoques],
             # Le modèle final est entraîné sur tous les moteurs, sans moteurs d'arrêt précoce :
             # on utilise donc le nombre d'époques médian retenu par l'arrêt précoce en validation.
             "epoques_finales": int(np.median(epoques))}
    print(f"\n-> Meilleure combinaison : {meilleur}")
    print(f"   RMSE CV = {choix['rmse_cv']:.2f}, époques médianes = {choix['epoques_finales']}")
    if cfg.ENREGISTRER:
        essais.sort_values("RMSE CV").to_csv(FIG_DIR / f"{prefixe}_grille.csv", index=False)
        (FIG_DIR / f"{prefixe}_choix.json").write_text(
            json.dumps(choix, indent=2, ensure_ascii=False), encoding="utf-8")
        enregistrer_fig(plot_recherche_grille(essais.drop(columns=["Écart-type plis", "Époques retenues"]),
                                              titre), f"{prefixe}_recherche_grille.png")
        enregistrer_fig(plot_courbes_apprentissage(historiques[i_best], f"meilleure combinaison, {prefixe}"),
                        f"{prefixe}_courbes_apprentissage.png")
    return choix


def etape_3_final(train, y_train, test, y_test, features, choix):
    print("\n" + "=" * 70 + "\nÉTAPE 3 · Modèle final et évaluation sur le jeu de test\n" + "=" * 70)
    params = dict(choix["params"])
    longueur = params.pop("longueur")
    print(f"Modèle : {choix['params']}, {choix['epoques_finales']} époques, "
          f"graines {cfg.GRAINES_FINALES}")

    # Prétraitement et fenêtres sur les 100 moteurs d'entraînement
    prep = ajuster_pretraitement(train, features)
    X, y, _ = fenetres_entrainement(train, y_train, features, prep, longueur, cfg.PLAFOND)
    X_test, moteurs_test = derniere_fenetre(test, features, prep, longueur)
    y_vrai = y_test.loc[moteurs_test, "RUL"].to_numpy()

    lignes, predictions, modeles = [], [], []
    for graine in cfg.GRAINES_FINALES:
        t0 = time.time()
        reseau, _ = entrainer(X, y, None, None, cfg.PLAFOND, graine=graine,
                              epoques_fixes=choix["epoques_finales"],
                              taille_lot=cfg.ENTRAINEMENT["taille_lot"], **params)
        y_pred = predire(reseau, X_test, cfg.PLAFOND)
        m = metriques(y_vrai, y_pred, cfg.PLAFOND)
        print(f"  graine {graine} : " + ", ".join(f"{k} = {v:.2f}" for k, v in m.items())
              + f"   ({time.time() - t0:.0f} s)")
        lignes.append({"Graine": graine, **m})
        predictions.append(y_pred)
        modeles.append(reseau)

    par_graine = pd.DataFrame(lignes).set_index("Graine")
    resume = par_graine.agg(["mean", "std"])
    print("\nMoyenne ± écart-type sur les graines (résultat principal) :")
    print(resume.round(2))

    n_g = len(cfg.GRAINES_FINALES)
    # Ensemble : moyenne des réseaux des différentes graines (même idée que le bagging, S11). Rapporté à part.
    y_ens = np.mean(predictions, axis=0)
    m_ens = metriques(y_vrai, y_ens, cfg.PLAFOND)
    print(f"Ensemble (moyenne des prédictions des {n_g} graines) : "
          + ", ".join(f"{k} = {v:.2f}" for k, v in m_ens.items()))

    if cfg.ENREGISTRER:
        par_graine.to_csv(FIG_DIR / "etape3_test_par_graine.csv")
        pd.DataFrame({"engine_id": moteurs_test, "RUL réelle": y_vrai,
                      **{f"RUL prédite graine {g}": p for g, p in zip(cfg.GRAINES_FINALES, predictions)},
                      "RUL prédite ensemble": y_ens}).to_csv(FIG_DIR / "etape3_predictions_test.csv",
                                                             index=False)
        nom = f"RNN ({choix['params']['cellule']}, ensemble {n_g} graines)"
        fig = plot_predictions(y_vrai, y_ens, nom)     # figure de l'équipe, réutilisée
        enregistrer_fig(fig, "predictions_test.png")

        # Trajectoires : moteurs de test observés le plus longtemps
        longueurs = test.groupby("engine_id").size().sort_values(ascending=False)
        trajectoires = []
        for moteur in longueurs.index[:cfg.N_MOTEURS_TRAJECTOIRE]:
            Xm = toutes_fenetres_moteur(test, moteur, features, prep, longueur)
            cycles = test.loc[test["engine_id"] == moteur, "cycle"].sort_values().to_numpy()
            vrai = y_test.loc[moteur, "RUL"] + (cycles[-1] - cycles)   # RUL réelle à chaque cycle
            pred = np.mean([predire(r, Xm, cfg.PLAFOND) for r in modeles], axis=0)
            trajectoires.append({"moteur": moteur, "cycles": cycles, "vrai": vrai, "pred": pred})
        enregistrer_fig(plot_trajectoires(trajectoires, cfg.PLAFOND), "trajectoires_test.png")

    rmse_cv = choix["rmse_cv"]
    return [
        {"Modèle": f"RNN {choix['params']['cellule']}", "Variante": f"moyenne {n_g} graines",
         "RMSE CV": rmse_cv, **{k: resume.loc["mean", k] for k in resume.columns}},
        {"Modèle": f"RNN {choix['params']['cellule']}", "Variante": f"ensemble {n_g} graines",
         "RMSE CV": rmse_cv, **m_ens, "y_pred": y_ens},
    ]


def comparer_equipe(train, y_train, test, y_test):
    # Refait exactement ce que fait main.py pour la régression linéaire, Ridge et SVR,
    # puis garde le meilleur de chaque famille SELON LA VALIDATION CROISÉE (comme main.py).
    print("\n" + "=" * 70 + "\nCOMPARAISON · méthodes de l'équipe (code de main.py)\n" + "=" * 70)
    from config import MODELES, VARIANTES
    from src.experiences import tester_variantes

    features = [c for c in train.columns if c not in ("engine_id", "cycle")]
    test_last = test.groupby("engine_id").last()
    resultats = []
    for nom, construire, params in MODELES:
        resultats += tester_variantes(nom, construire, params, VARIANTES,
                                      train, features, y_train, test_last, y_test)
    lignes = []
    for famille in (["Régression linéaire", "Ridge"], ["SVR"]):
        r = min((r for r in resultats if r["Modèle"] in famille), key=lambda r: r["RMSE CV"])
        lignes.append({"Modèle": r["Modèle"], "Variante": r["Variante"], "RMSE CV": r["RMSE CV"],
                       **metriques(y_test["RUL"].to_numpy(), r["y_pred"], cfg.PLAFOND)})
    return lignes


def choisir_hyperparametres(train, y_train, features, recherche):
    """Étapes 1, 2 et 2b (selon config_rnn.RUN) si recherche=True ; sinon relit le choix enregistré."""
    choix = None
    if recherche:
        if cfg.RUN["Comparaison cellules"]:
            cellule = etape_1_cellules(train, y_train, features)
        else:
            cellule = cfg.CELLULE_PAR_DEFAUT
        if cfg.RUN["Recherche grille"]:
            choix = recherche_grille(train, y_train, features, {**cfg.BASE, "cellule": cellule},
                                     cfg.GRILLE, f"ÉTAPE 2 · Recherche en grille ({cellule})", "etape2")
        if cfg.RUN["Recherche fine"]:
            if choix is None:   # étape 2 déjà faite lors d'une exécution précédente
                choix = json.loads((FIG_DIR / "etape2_choix.json").read_text(encoding="utf-8"))
            choix = recherche_grille(train, y_train, features, choix["params"], cfg.GRILLE_FINE,
                                     f"ÉTAPE 2b · Recherche fine autour du gagnant ({choix['params']['cellule']})",
                                     "etape2b")
        if choix is not None and cfg.ENREGISTRER:
            CHOIX.write_text(json.dumps(choix, indent=2, ensure_ascii=False), encoding="utf-8")
    if choix is None and CHOIX.exists():
        choix = json.loads(CHOIX.read_text(encoding="utf-8"))   # choix d'une exécution précédente
        print(f"\nChoix d'hyperparamètres relus dans {CHOIX} : {choix['params']}")
    return choix


def executer_rnn(train, y_train, test, y_test, *, recherche=False, enregistrer=True):
    """Point d'entrée utilisé par main.py (RUN["RNN"] et RUN["Recherche RNN"] dans config.py).

    recherche=False : modèle final seulement (étape 3), avec les hyperparamètres déjà choisis
                      dans results/rnn/choix_hyperparametres.json (environ 2 min).
    recherche=True  : refait aussi les étapes 1, 2 et 2b de config_rnn.RUN (environ 1 h).
    Retourne des lignes de résultats au même format que tester_variantes (src/experiences.py),
    pour que le RNN apparaisse dans les tableaux et les graphiques de main.py.
    """
    cfg.ENREGISTRER = enregistrer
    if cfg.N_THREADS:
        torch.set_num_threads(cfg.N_THREADS)
    print("\n" + "=" * 70 + "\nRÉSEAU RÉCURRENT (GRU) · démarche : doc/rnn_demarche.md\n" + "=" * 70)
    features = colonnes_mesures(train)
    choix = choisir_hyperparametres(train, y_train, features, recherche)
    if choix is None:
        raise RuntimeError("Aucun choix d'hyperparamètres : lancer la recherche (RUN['Recherche RNN']).")
    return etape_3_final(train, y_train, test, y_test, features, choix)


def main():
    if cfg.N_THREADS:
        torch.set_num_threads(cfg.N_THREADS)
    if cfg.ENREGISTRER:
        sys.stdout = Journal(FIG_DIR / "journal_execution.txt")
    debut = time.time()
    print("\n" + "#" * 70 + f"\n# Exécution du {time.strftime('%Y-%m-%d %H:%M')}   étapes : "
          + ", ".join(k for k, v in cfg.RUN.items() if v) + "\n" + "#" * 70)

    train, test = load_data()
    y_train, y_test = prepare_RUL(train)
    features = colonnes_mesures(train)

    recherche = any(cfg.RUN[k] for k in ("Comparaison cellules", "Recherche grille", "Recherche fine"))
    choix = choisir_hyperparametres(train, y_train, features, recherche)

    lignes = []
    if cfg.RUN["Modèle final"]:
        if choix is None:
            raise RuntimeError("Lancer d'abord l'étape 2 pour choisir les hyperparamètres.")
        lignes += etape_3_final(train, y_train, test, y_test, features, choix)
    if cfg.RUN["Comparer équipe"]:
        lignes = comparer_equipe(train, y_train, test, y_test) + lignes

    if lignes:
        tableau = pd.DataFrame(lignes).drop(columns="y_pred", errors="ignore")
        tableau.index = tableau["Modèle"] + " | " + tableau["Variante"]
        print("\n" + "=" * 70 + "\nTABLEAU FINAL · FD001, 100 moteurs de test (erreurs en cycles)\n" + "=" * 70)
        print(tableau.drop(columns=["Modèle", "Variante"]).round(2))
        if cfg.ENREGISTRER:
            tableau.drop(columns=["Modèle", "Variante"]).round(3).to_csv(FIG_DIR / "tableau_final.csv")
            fig = plot_resultats(tableau[["RMSE", "MAE"]].round(2), "Toutes les méthodes")
            enregistrer_fig(fig, "comparaison_methodes.png")

    print(f"\nDurée totale : {(time.time() - debut) / 60:.1f} min")
    plt.show()


if __name__ == "__main__":
    main()
