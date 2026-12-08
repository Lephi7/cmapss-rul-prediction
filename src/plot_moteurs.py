from pathlib import Path
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import DATASET

CAPTEUR = "sensor_2"
MOTEURS = (1, 2, 3)

def dossier_figures(dataset):
    return Path(__file__).resolve().parents[1] / "results" / "figures" / dataset
 
def plot_moteurs(train, test, *, enregistrer=False, dataset=DATASET):
    fig = plt.figure(figsize=(12, 7.5), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.2))
    ax_train = fig.add_subplot(grid[0, 0])
    ax_test = fig.add_subplot(grid[0, 1], sharey=ax_train)
    ax_capteur = fig.add_subplot(grid[1, :])
 
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.09)
    grid.update(wspace=0.19, hspace=0.62)
    fig.text(
        0.08, 0.945, "Cycles et mesures des moteurs",
        fontsize=22, fontweight="bold", color="#18243a",
    )
    fig.text(
        0.08, 0.903, f"NASA C-MAPSS {dataset} · Données simulées",
        fontsize=11, color="#4b5e72",
    )
 
    for ax, donnees, titre, couleur in (
        (ax_train, train, "Entraînement · jusqu’à la panne", "#286087"),
        (ax_test, test, "Test · observation interrompue avant la panne", "#00806e"),
    ):
        # Un cycle est compté une fois par moteur.
        cycles = donnees.groupby("engine_id")["cycle"].nunique()
        ax.bar(cycles.index, cycles.values, width=0.84, color=couleur)
        ax.set_title(titre, loc="left", fontweight="bold", fontsize=11, pad=10)
        ax.set_xlabel("Identifiant du moteur")
        ax.set_ylim(bottom=0)
 
    ax_train.set_ylabel("Nombre de cycles observés")
    ax_test.tick_params(labelleft=False)
 
    for moteur, couleur in zip(MOTEURS, ("#286087", "#a7511e", "#00806e")):
        mesure = train.loc[train["engine_id"] == moteur].sort_values("cycle")
        ax_capteur.plot(
            mesure["cycle"], mesure[CAPTEUR],
            label=f"Moteur {moteur}", color=couleur, linewidth=1.4,
        )
 
    ax_capteur.set_title(
        f"Évolution de {CAPTEUR} · moteurs d’entraînement",
        loc="left", fontweight="bold", fontsize=11, pad=10,
    )
    ax_capteur.set_xlabel("Cycle")
    ax_capteur.set_ylabel("Valeur mesurée")
    ax_capteur.legend(ncol=3, loc="upper left", frameon=False)
 
    for ax in (ax_train, ax_test, ax_capteur):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e7ef", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#9aabba")
        ax.tick_params(axis="both", labelsize=9, colors="#364960")
 
    if enregistrer:
        DESTINATION_EXEMPLE = dossier_figures(dataset) / f"visualisation_{dataset}.png"
        DESTINATION_EXEMPLE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(DESTINATION_EXEMPLE, dpi=160)
        print(f"Graphique enregistré dans {DESTINATION_EXEMPLE}")
 
    return fig
 
def plot_resultats(tableau, titre="Régression linéaire", *, enregistrer=False, dataset=DATASET):
    x = np.arange(len(tableau))  # une position par variante
    largeur = 0.38
 
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.25)
    fig.text(
        0.08, 0.92, f"{titre} · comparaison des variantes",
        fontsize=18, fontweight="bold", color="#18243a",
    )
    fig.text(
        0.08, 0.87, f"NASA C-MAPSS {dataset} · Erreur sur les moteurs de test (en cycles)",
        fontsize=11, color="#4b5e72",
    )
 
    b1 = ax.bar(x - largeur / 2, tableau["RMSE"], largeur, label="RMSE", color="#286087")
    b2 = ax.bar(x + largeur / 2, tableau["MAE"], largeur, label="MAE", color="#00806e")
    ax.bar_label(b1, fmt="%.1f", fontsize=8, color="#364960", padding=2)
    ax.bar_label(b2, fmt="%.1f", fontsize=8, color="#364960", padding=2)
 
    ax.set_xticks(x)
    ax.set_xticklabels(tableau.index, rotation=25, ha="right")
    ax.set_ylabel("Erreur (cycles)")
    ax.set_ylim(bottom=0)
    ax.legend(ncol=2, loc="upper right", frameon=False)
 
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e7ef", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9aabba")
    ax.tick_params(axis="both", labelsize=9, colors="#364960")
 
    rmse_min = tableau["RMSE"].min()
    ax.axhline(rmse_min, ls="--", lw=1, color="#9aabba", zorder=0)
    ax.text(len(tableau) - 0.5, rmse_min, f"RMSE min = {rmse_min:.1f}",
            ha="right", va="bottom", fontsize=8, color="#530000")
 
    if enregistrer:
        DESTINATION_LINEAR = dossier_figures(dataset) / f"resultats_{dataset}.png"
        DESTINATION_LINEAR.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(DESTINATION_LINEAR, dpi=160)
        print(f"Graphique enregistré dans {DESTINATION_LINEAR}")
 
    return fig
 
def plot_predictions(y_vrai, y_pred, titre="Régression linéaire", *, enregistrer=False, dataset=DATASET):
    y_vrai = np.asarray(y_vrai).ravel()
    y_pred = np.asarray(y_pred).ravel()
    ordre = np.argsort(y_vrai)                     # moteurs triés par vraie RUL
    lim = max(y_vrai.max(), y_pred.max()) * 1.05
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="white",
                                   gridspec_kw={"width_ratios": (1, 1.6)})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.11, wspace=0.22)
    fig.text(0.07, 0.92, f"{titre} · RUL prédite vs réelle",
             fontsize=18, fontweight="bold", color="#18243a")
    fig.text(0.07, 0.87, f"NASA C-MAPSS {dataset} · {len(y_vrai)} moteurs de test (en cycles)",
             fontsize=11, color="#4b5e72")
 
    # gauche : nuage prédit vs vrai
    ax1.scatter(y_vrai, y_pred, s=22, color="#286087", alpha=0.8)
    ax1.plot([0, lim], [0, lim], ls="--", color="#9aabba", label="Prédiction parfaite")
    ax1.set_xlim(0, lim); ax1.set_ylim(0, lim)
    ax1.set_xlabel("RUL réelle"); ax1.set_ylabel("RUL prédite")
    ax1.legend(frameon=False, loc="upper left")
 
    # droite : chaque moteur, trié par RUL réelle
    x = np.arange(len(y_vrai))
    ax2.plot(x, y_vrai[ordre], color="#18243a", lw=1.6, label="RUL réelle")
    ax2.scatter(x, y_pred[ordre], s=18, color="#00806e", label="RUL prédite")
    ax2.vlines(x, y_vrai[ordre], y_pred[ordre], color="#00806e", alpha=0.3, lw=1)
    ax2.set_xlabel("Moteurs de test (triés par RUL réelle)"); ax2.set_ylabel("RUL (cycles)")
    ax2.legend(frameon=False, loc="upper left")
 
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.grid(color="#e0e7ef", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#9aabba")
        ax.tick_params(labelsize=9, colors="#364960")
 
    if enregistrer:
        FIG_DIR = dossier_figures(dataset)
        FIG_DIR.mkdir(parents=True, exist_ok=True)

        famille = titre.split(":")[0].strip().lower()
        famille = famille.replace(" ", "_").replace("é", "e")

        destination = FIG_DIR / f"predictions_{famille}.png"

        fig.savefig(destination, dpi=160)
        print(f"Graphique enregistré dans {destination}")

    return fig
 
def plot_recherche(gs, titre="SVR RBF", *, enregistrer=False, dataset=DATASET):
    # Un panneau par hyperparamètre : RMSE de validation (GroupKFold) selon sa valeur.
    # Marche pour n'importe quel GridSearchCV (SVR, MLP, Ridge...), peu importe le nombre de paramètres.
    essais = pd.DataFrame(gs.cv_results_["params"])
    essais.columns = [c.split("__")[-1] for c in essais.columns]  # "svr__C" -> "C"
    essais["RMSE val"] = -gs.cv_results_["mean_test_score"]
 
    # on garde seulement les paramètres qui varient dans la grille
    params = [p for p in essais.columns[:-1] if essais[p].astype(str).nunique() > 1]
    meilleur = essais["RMSE val"].min()
 
    fig, axes = plt.subplots(1, len(params), figsize=(3.6 * len(params) + 1, 5),
                             facecolor="white", sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.14, wspace=0.12)
    fig.text(0.08, 0.92, f"{titre} · recherche des hyperparamètres",
             fontsize=18, fontweight="bold", color="#18243a")
    fig.text(0.08, 0.86, f"NASA C-MAPSS {dataset} · RMSE de validation (GroupKFold par moteur), "
                         f"{len(essais)} combinaisons",
             fontsize=11, color="#4b5e72")
 
    for ax, p in zip(axes, params):
        valeurs = essais[p].astype(str)       # en texte : marche aussi pour "scale" ou (64, 32)
        ordre = pd.unique(valeurs)            # dans l'ordre de la grille
        x = np.arange(len(ordre))
 
        # points pâles : toutes les combinaisons qui utilisent cette valeur
        for i, v in enumerate(ordre):
            rmse_v = essais.loc[valeurs == v, "RMSE val"]
            ax.scatter(np.full(len(rmse_v), i), rmse_v, s=14, color="#9aabba", alpha=0.6)
 
        # courbe : la meilleure RMSE pour chaque valeur (les autres paramètres au mieux)
        rmse = [essais.loc[valeurs == v, "RMSE val"].min() for v in ordre]
        ax.plot(x, rmse, "o-", color="#286087", lw=1.6, ms=6)
        i_min = int(np.argmin(rmse))
        ax.scatter(x[i_min], rmse[i_min], s=70, color="#a7511e", zorder=3)
 
        ax.set_xticks(x)
        ax.set_xticklabels(ordre)
        ax.set_xlim(-0.4, len(ordre) - 0.6)
        ax.set_title(p, loc="left", fontweight="bold", fontsize=11, pad=8)
 
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e7ef", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#9aabba")
        ax.tick_params(axis="both", labelsize=9, colors="#364960")
 
    axes[0].set_ylabel("RMSE de validation (cycles)")
    axes[-1].text(len(pd.unique(essais[params[-1]].astype(str))) - 0.6, meilleur,
                  f"meilleure = {meilleur:.2f}", ha="right", va="bottom",
                  fontsize=8, color="#530000")
 
    if enregistrer:
        FIG_DIR = dossier_figures(dataset)
        destination = FIG_DIR / f"recherche_{titre.lower().replace(' ', '_')}.png"

        FIG_DIR.mkdir(parents=True, exist_ok=True)

        fig.savefig(destination, dpi=160)
        print(f"Graphique enregistré dans {destination}")
        
    return fig
 
