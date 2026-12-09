
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


DEST = (
    Path(__file__).resolve().parent
    / "results" / "figures" / "comparaison_FD002"
)

BLEU = "#286087"
GRIS = "#9aabba"
VERT = "#00806e"

METRIQUES = [
    "RMSE CV",
    "RMSE",
    "MAE",
    "RMSE plafonnée",
    "RMSE critique"
]

ETIQUETTES = [
    "RMSE\nvalidation",
    "RMSE\ntest",
    "MAE\ntest",
    "RMSE\nplafonnée",
    "RMSE\ncritique"
]

BASE = f"RUL plafonnée ({config.PLAFOND})"
CONDITION = "Normalisation par condition"


# ==========================================
# Sauvegarde des graphiques et des tableaux
# ==========================================

def sauver(fig, nom, enregistrer):

    if enregistrer:
        DEST.mkdir(parents=True, exist_ok=True)

        destination = DEST / f"{nom}.png"

        fig.savefig(
            destination,
            dpi=200,
            bbox_inches="tight",
            facecolor="white"
        )

        print(f"Graphique enregistré : {destination}")


def csv(table, nom, enregistrer=True):

    if enregistrer:
        DEST.mkdir(parents=True, exist_ok=True)

        table.rename(columns={
            "RMSE": "RMSE test",
            "MAE": "MAE test"
        }).to_csv(
            DEST / f"{nom}.csv",
            index=False,
            encoding="utf-8-sig"
        )


def sauvegarder_recherches(recherche, finale):

    if recherche is not None:
        csv(recherche[0],
            f"ridge_recherche_pas{config.PAS_VALIDATION}")
        csv(recherche[1],
            f"svr_recherche_pas{config.PAS_VALIDATION}")

    if finale is not None:
        csv(finale[0], "ridge_validation_pas1")
        csv(finale[1], "svr_validation_pas1")


# ==========================================
# Mise en forme des graphiques
# ==========================================

def barres(ax, x, valeurs, largeur, label, couleur):

    b = ax.bar(
        x, valeurs, largeur,
        label=label,
        color=couleur
    )

    ax.bar_label(b, fmt="%.2f", padding=3, fontsize=9)


def style(ax, titre, ylabel, valeurs):

    ax.set_title(titre, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)

    valeurs = np.asarray(valeurs, dtype=float)

    if np.isfinite(valeurs).any():
        ax.set_ylim(0, max(1, np.nanmax(valeurs) * 1.28))

    ax.legend(frameon=False, loc="upper center", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# ==========================================
# Graphiques d'optimisation
# ==========================================

def graphiques_optimisation(recherche, *, enregistrer=True):

    if recherche is None:
        return

    ridge, svr = recherche

    # Optimisation Ridge
    fig, ax = plt.subplots(
        figsize=(8, 5),
        layout="constrained"
    )

    ridge = ridge.sort_values("alpha")
    best = ridge.loc[ridge["RMSE CV"].idxmin()]

    ax.plot(
        ridge["alpha"],
        ridge["RMSE CV"] - best["RMSE CV"],
        "o-",
        color=BLEU
    )

    ax.scatter(
        best["alpha"], 0,
        color=VERT, s=65, zorder=3
    )

    ax.set_xscale("log")

    ax.set_xticks(
        ridge["alpha"],
        [f"{a:g}" for a in ridge["alpha"]]
    )

    ax.set(
        xlabel="Alpha",
        ylabel="Écart au meilleur RMSE CV (cycles)",
        title="FD002 — Sensibilité de Ridge à la régularisation"
    )

    ax.text(
        0.02, 0.88,
        f"Validation : {config.N_FOLDS} plis, "
        f"pas={config.PAS_VALIDATION}\n"
        f"RMSE minimal : {best['RMSE CV']:.6f} cycles "
        f"(alpha={best['alpha']:g})",
        transform=ax.transAxes
    )

    ax.grid(alpha=0.2)

    sauver(fig, "03_optimisation_ridge", enregistrer)

    # Optimisation SVR
    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4.6),
        sharey=True,
        layout="constrained"
    )

    for ax, param in zip(axes, ["C", "gamma", "epsilon"]):

        vals = sorted(svr[param].unique())
        scores = []

        for i, v in enumerate(vals):

            essais = svr.loc[
                svr[param] == v, "RMSE CV"
            ]

            ax.scatter(
                np.full(len(essais), i),
                essais,
                color=GRIS,
                alpha=0.65,
                s=24
            )

            scores.append(essais.min())

        ax.plot(
            range(len(vals)),
            scores,
            "o-",
            color=BLEU
        )

        j = int(np.argmin(scores))

        ax.scatter(
            j, scores[j],
            s=65, color=VERT, zorder=4
        )

        ax.set_xticks(
            range(len(vals)),
            [f"{v:g}" for v in vals]
        )

        ax.set_xlabel(param)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("RMSE CV (cycles)")

    fig.suptitle(
        f"FD002 — Recherche du SVR RBF "
        f"({len(svr)} essais, pas={config.PAS_VALIDATION})",
        fontweight="bold"
    )

    sauver(fig, "04_optimisation_svr", enregistrer)


# ==========================================
# Comparaison FD001 et FD002
# ==========================================

def comparer_fd002(
    fd001, fd002, *,
    recherche=None,
    finale=None,
    enregistrer=True
):

    if fd001.empty or fd002.empty:
        print("Comparaison indisponible : résultats manquants.")
        return

    m1 = fd001[fd001["Modèle"] == "SVR"]

    m2 = fd002[
        fd002["Modèle"] == "SVR"
    ].set_index("Variante")

    # Comparaison des performances SVR
    if (
        not m1.empty
        and {BASE, CONDITION}.issubset(m2.index)
    ):

        best = m1.loc[m1["RMSE CV"].idxmin()]

        labels = [
            f"FD001 — {best['Variante']}",
            "FD002 — sans normalisation par condition",
            "FD002 — avec normalisation par condition"
        ]

        svr = pd.DataFrame([
            best[METRIQUES].to_dict(),
            m2.loc[BASE, METRIQUES].to_dict(),
            m2.loc[CONDITION, METRIQUES].to_dict()
        ], index=labels)

        csv(
            svr.rename_axis("Configuration").reset_index(),
            "svr_comparaison",
            enregistrer
        )

        fig, ax = plt.subplots(
            figsize=(12, 6),
            layout="constrained"
        )

        x = np.arange(len(METRIQUES))

        for i, (nom, valeurs) in enumerate(svr.iterrows()):

            barres(
                ax,
                x + (i - 1) * 0.25,
                valeurs.to_numpy(dtype=float),
                0.24,
                nom,
                [BLEU, GRIS, VERT][i]
            )

        ax.set_xticks(x, ETIQUETTES)

        style(
            ax,
            "C-MAPSS — Comparaison des performances du SVR",
            "Erreur (cycles)",
            svr
        )

        sauver(
            fig,
            "01_comparaison_svr_FD001_FD002",
            enregistrer
        )

    else:
        print("Comparaison SVR indisponible.")

    # Comparaison avant et après normalisation
    lignes = []

    for nom, groupe in fd002.groupby("Modèle", sort=False):

        g = groupe.set_index("Variante")

        if {BASE, CONDITION}.issubset(g.index):

            for etat, variante in [
                ("Sans", BASE),
                ("Avec", CONDITION)
            ]:

                lignes.append({
                    "Modèle": nom,
                    "Normalisation par condition": etat,
                    **g.loc[variante, METRIQUES].to_dict()
                })

    if lignes:

        table = pd.DataFrame(lignes)

        csv(table, "normalisation", enregistrer)

        modeles = table["Modèle"].unique()
        x = np.arange(len(modeles))

        graphiques = [
            (
                "RMSE",
                "Effet de la normalisation par condition",
                "02_effet_normalisation"
            ),
            (
                "RMSE critique",
                "Erreur à moins de 50 cycles de la panne",
                "05_zone_critique"
            )
        ]

        for mesure, titre, fichier in graphiques:

            fig, ax = plt.subplots(
                figsize=(9, 5),
                layout="constrained"
            )

            for i, (etat, couleur) in enumerate([
                ("Sans", BLEU),
                ("Avec", VERT)
            ]):

                v = table[
                    table["Normalisation par condition"] == etat
                ].set_index("Modèle").loc[modeles, mesure]

                barres(
                    ax,
                    x + (i - 0.5) * 0.34,
                    v,
                    0.33,
                    f"{etat} normalisation par condition",
                    couleur
                )

            ax.set_xticks(x, modeles)

            style(
                ax,
                f"FD002 — {titre}",
                f"{mesure} (cycles)",
                table[mesure]
            )

            sauver(fig, fichier, enregistrer)

    graphiques_optimisation(
        recherche,
        enregistrer=enregistrer
    )

    if enregistrer:
        sauvegarder_recherches(recherche, finale)


if __name__ == "__main__":

    racine = DEST.parent

    tables = [
        pd.read_csv(racine / d / f"metriques_{d}.csv")
        for d in ("FD001", "FD002")
    ]

    comparer_fd002(
        *tables,
        enregistrer=config.ENREGISTRER
    )

    plt.show()
