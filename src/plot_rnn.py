# Figures de l'expérience RNN, dans le même style que src/plot_moteurs.py.
# Les figures déjà codées par l'équipe (plot_predictions, plot_resultats) sont réutilisées
# dans main_rnn.py ; ici on ajoute seulement celles propres au réseau récurrent.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parents[1] / "results" / "rnn"
COULEURS = ("#286087", "#a7511e", "#00806e", "#7a4c9c", "#9aabba")


def _style(ax, grille="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grille, color="#e0e7ef", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9aabba")
    ax.tick_params(axis="both", labelsize=9, colors="#364960")


def _titres(fig, titre, sous_titre, x=0.08):
    fig.text(x, 0.92, titre, fontsize=18, fontweight="bold", color="#18243a")
    fig.text(x, 0.865, sous_titre, fontsize=11, color="#4b5e72")


def enregistrer_fig(fig, nom):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    chemin = FIG_DIR / nom
    fig.savefig(chemin, dpi=160)
    print(f"Graphique enregistré dans {chemin}")


def plot_comparaison_cellules(tableau):
    # tableau : index = cellule, colonnes "RMSE CV" et "RMSE plis" (liste des 5 plis)
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    fig.subplots_adjust(left=0.12, right=0.96, top=0.78, bottom=0.12)
    _titres(fig, "Étape 1 · RNN simple vs LSTM vs GRU",
            f"FD001 · RMSE de validation croisée (GroupKFold par moteur, "
            f"{len(tableau['RMSE plis'].iloc[0])} plis)", x=0.12)

    x = np.arange(len(tableau))
    barres = ax.bar(x, tableau["RMSE CV"], width=0.55, color=COULEURS[:len(tableau)])
    ax.bar_label(barres, fmt="%.2f", label_type="center", fontsize=11, color="white", fontweight="bold")
    for i, plis in enumerate(tableau["RMSE plis"]):           # points : chaque pli
        ax.scatter(np.full(len(plis), i) + np.linspace(-0.12, 0.12, len(plis)), plis,
                   s=16, color="#18243a", alpha=0.6, zorder=3,
                   label="Pli de validation" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(tableau.index)
    ax.set_ylabel("RMSE de validation (cycles)")
    ax.set_ylim(0, max(max(p) for p in tableau["RMSE plis"]) * 1.15)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=1)
    _style(ax)
    return fig


def plot_recherche_grille(essais, titre):
    # essais : DataFrame, une ligne par combinaison, colonnes = hyperparamètres + "RMSE CV"
    params = [p for p in essais.columns if p != "RMSE CV" and essais[p].nunique() > 1]
    fig, axes = plt.subplots(1, len(params), figsize=(3.6 * len(params) + 1, 5),
                             facecolor="white", sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.14, wspace=0.12)
    _titres(fig, titre.replace("ÉTAPE", "Étape"),
            f"FD001 · RMSE de validation (GroupKFold par moteur), {len(essais)} combinaisons")

    for ax, p in zip(axes, params):
        valeurs = sorted(essais[p].unique())
        x = np.arange(len(valeurs))
        for i, v in enumerate(valeurs):                # points pâles : toutes les combinaisons
            r = essais.loc[essais[p] == v, "RMSE CV"]
            ax.scatter(np.full(len(r), i), r, s=14, color="#9aabba", alpha=0.7)
        meilleurs = [essais.loc[essais[p] == v, "RMSE CV"].min() for v in valeurs]
        ax.plot(x, meilleurs, "o-", color="#286087", lw=1.6, ms=6)
        i_min = int(np.argmin(meilleurs))
        ax.scatter(x[i_min], meilleurs[i_min], s=70, color="#a7511e", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in valeurs])
        ax.set_xlim(-0.4, len(valeurs) - 0.6)
        ax.set_title(p, loc="left", fontweight="bold", fontsize=11, pad=8)
        _style(ax)
    axes[0].set_ylabel("RMSE de validation (cycles)")
    return fig


def plot_courbes_apprentissage(historiques, titre):
    # Une courbe par pli : RMSE sur les moteurs d'entraînement (fit) et d'arrêt précoce
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    fig.subplots_adjust(left=0.1, right=0.96, top=0.78, bottom=0.12)
    _titres(fig, f"Courbes d'apprentissage · {titre}",
            "RMSE (cycles) à chaque époque, un trait par pli · ● = époque retenue (arrêt précoce)",
            x=0.1)
    for i, h in enumerate(historiques):
        ep = np.arange(1, len(h["rmse_fit"]) + 1)
        ax.plot(ep, h["rmse_fit"], color="#286087", lw=1.2, alpha=0.7,
                label="Moteurs d'entraînement" if i == 0 else None)
        ax.plot(ep, h["rmse_arret"], color="#a7511e", lw=1.2, alpha=0.7,
                label="Moteurs d'arrêt précoce" if i == 0 else None)
        b = h["meilleure_epoque"]
        ax.scatter(b, h["rmse_arret"][b - 1], color="#a7511e", s=30, zorder=3)
    ax.set_xlabel("Époque")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    _style(ax, "both")
    return fig


def plot_trajectoires(trajectoires, plafond):
    # trajectoires : liste de dicts {moteur, cycles, vrai, pred}
    n = len(trajectoires)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n + 1, 4.8), facecolor="white",
                             sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.07, right=0.98, top=0.74, bottom=0.14, wspace=0.1)
    _titres(fig, "RUL prédite au fil des cycles · moteurs de test",
            "Le réseau est appliqué à chaque cycle observé (fenêtre glissante) · "
            "au-dessus du plafond, le réseau ne peut pas distinguer les moteurs sains", x=0.07)
    for ax, t in zip(axes, trajectoires):
        ax.plot(t["cycles"], t["vrai"], color="#18243a", lw=1.6, label="RUL réelle")
        ax.plot(t["cycles"], t["pred"], color="#00806e", lw=1.4, label="RUL prédite")
        ax.axhline(plafond, color="#9aabba", ls="--", lw=1, label=f"Plafond appris ({plafond})")
        ax.set_title(f"Moteur {t['moteur']}", loc="left", fontweight="bold", fontsize=11)
        ax.set_xlabel("Cycle")
        ax.set_ylim(bottom=0)
        _style(ax, "both")
    axes[0].set_ylabel("RUL (cycles)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    return fig
