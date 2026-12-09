# Réseau de neurones récurrent (RNN simple, LSTM ou GRU) pour prédire la RUL, avec PyTorch.
#
# Rappel du cours (S10, réseau récurrent) :
#   - Un réseau récurrent lit la séquence un cycle à la fois. À chaque cycle t, il combine
#     la mesure x_t et son état interne h_{t-1} pour produire un nouvel état h_t.
#     « Dérouler » le réseau = la même cellule (mêmes poids) appliquée à chaque cycle.
#   - RNN simple : perd vite l'information lointaine (gradient qui s'atténue).
#   - LSTM : ajoute une cellule de mémoire contrôlée par des portes (entrée, oubli, sortie).
#   - GRU : LSTM simplifié (entrée et oubli combinés en une seule porte), moins de paramètres.
#
# Architecture utilisée ici :
#   séquence (W cycles × 14 capteurs)
#     -> couche(s) récurrente(s)                [RNN / LSTM / GRU, taille cachée H]
#     -> état du DERNIER cycle h_W              (résume toute la fenêtre)
#     -> dropout -> couche dense H/2 + ReLU     (petit perceptron multicouche, S7)
#     -> 1 neurone de sortie linéaire           (régression : RUL / plafond)
#
# Entraînement (S7-S8) : erreur quadratique (MSE), rétropropagation, optimiseur Adam,
# mini-lots, dropout (régularisation) et arrêt précoce sur des moteurs de validation.

import copy

import numpy as np
import torch
from torch import nn

CELLULES = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}


def fixer_graine(graine):
    # Rend les résultats reproductibles (même initialisation des poids, même ordre des mini-lots)
    np.random.seed(graine)
    torch.manual_seed(graine)


class ReseauRecurrent(nn.Module):
    def __init__(self, n_entrees, cellule="LSTM", taille_cachee=64, n_couches=1, dropout=0.2):
        super().__init__()
        self.recurrent = CELLULES[cellule](
            input_size=n_entrees,
            hidden_size=taille_cachee,
            num_layers=n_couches,
            batch_first=True,                                # entrée de forme (lot, W, capteurs)
            dropout=dropout if n_couches > 1 else 0.0,       # dropout entre couches récurrentes
        )
        self.tete = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(taille_cachee, taille_cachee // 2),
            nn.ReLU(),
            nn.Linear(taille_cachee // 2, 1),
        )

    def forward(self, x):
        sorties, _ = self.recurrent(x)        # sorties : (lot, W, H), un état par cycle
        dernier = sorties[:, -1, :]           # état après le dernier cycle de la fenêtre
        return self.tete(dernier).squeeze(-1)


def _en_tenseurs(X, y=None):
    X = torch.as_tensor(X, dtype=torch.float32)
    return X if y is None else (X, torch.as_tensor(y, dtype=torch.float32))


def predire(modele, X, plafond, taille_lot=1024):
    # Prédit la RUL (en cycles) pour un tableau de fenêtres X (N, W, capteurs)
    modele.eval()                               # désactive le dropout
    X = _en_tenseurs(X)
    with torch.no_grad():
        y = torch.cat([modele(X[i:i + taille_lot]) for i in range(0, len(X), taille_lot)])
    # La sortie est apprise à l'échelle [0, 1] (RUL / plafond) -> on revient en cycles.
    # On borne à [0, plafond] : une RUL négative ou au-dessus du plafond appris n'a pas de sens.
    return np.clip(y.numpy() * plafond, 0, plafond)


def entrainer(X_fit, y_fit, X_arret, y_arret, plafond, cellule="LSTM", taille_cachee=64,
              n_couches=1, dropout=0.2, lr=1e-3, taille_lot=256, max_epoques=100,
              patience=10, epoques_fixes=None, graine=0, verbose=False):
    """Entraîne un réseau récurrent et retourne (modèle, historique).

    X_fit, y_fit     : fenêtres et RUL (plafonnées) servant à corriger les poids
    X_arret, y_arret : fenêtres de moteurs mis de côté pour l'ARRÊT PRÉCOCE. On garde les poids
                       de l'époque où leur erreur est la plus basse, et on arrête si elle ne
                       baisse plus pendant `patience` époques. Mettre None si epoques_fixes est donné.
    epoques_fixes    : si donné, on entraîne exactement ce nombre d'époques sans arrêt précoce
                       (utilisé pour le modèle final, entraîné sur tous les moteurs).
    """
    fixer_graine(graine)
    modele = ReseauRecurrent(X_fit.shape[2], cellule, taille_cachee, n_couches, dropout)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr)
    perte = nn.MSELoss()

    # Cible normalisée : RUL / plafond, entre 0 et 1 (gradients d'ordre de grandeur raisonnable)
    X_t, y_t = _en_tenseurs(X_fit, np.asarray(y_fit) / plafond)
    n = len(X_t)

    historique = {"rmse_fit": [], "rmse_arret": []}
    meilleur_rmse, meilleurs_poids, meilleure_epoque = np.inf, None, 0
    n_epoques = epoques_fixes or max_epoques

    for epoque in range(1, n_epoques + 1):
        # --- une époque = un passage sur toutes les fenêtres, en mini-lots mélangés ---
        modele.train()
        ordre = torch.randperm(n)
        somme = 0.0
        for i in range(0, n, taille_lot):
            lot = ordre[i:i + taille_lot]
            optimiseur.zero_grad()
            erreur = perte(modele(X_t[lot]), y_t[lot])
            erreur.backward()                  # rétropropagation (à travers le temps, réseau déroulé)
            # Limite la norme du gradient : évite les « explosions » du gradient,
            # un problème connu des réseaux récurrents (S10).
            nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            optimiseur.step()
            somme += erreur.item() * len(lot)
        historique["rmse_fit"].append(np.sqrt(somme / n) * plafond)   # RMSE en cycles

        # --- arrêt précoce sur les moteurs mis de côté ---
        if X_arret is not None:
            rmse = np.sqrt(np.mean((predire(modele, X_arret, plafond) - y_arret) ** 2))
            historique["rmse_arret"].append(rmse)
            if rmse < meilleur_rmse:
                meilleur_rmse, meilleure_epoque = rmse, epoque
                meilleurs_poids = copy.deepcopy(modele.state_dict())
            elif epoque - meilleure_epoque >= patience:
                break
        if verbose:
            msg = f"  époque {epoque:3d}  RMSE fit = {historique['rmse_fit'][-1]:6.2f}"
            if X_arret is not None:
                msg += f"  RMSE arrêt = {historique['rmse_arret'][-1]:6.2f}"
            print(msg)

    if meilleurs_poids is not None:
        modele.load_state_dict(meilleurs_poids)   # on revient à la meilleure époque
    historique["meilleure_epoque"] = meilleure_epoque if X_arret is not None else n_epoques
    return modele, historique
