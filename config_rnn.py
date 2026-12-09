"""
Configuration de l'expérience RNN (réseau récurrent) sur C-MAPSS FD001.

Fichier séparé de config.py pour ne pas entrer en conflit avec les réglages de la
régression linéaire et du SVR. Les réglages COMMUNS (plafond de RUL, nombre de plis)
sont importés de config.py, pour que toutes les méthodes soient évaluées de la même façon.
"""

from config import N_FOLDS, PLAFOND  # noqa: F401  (réutilisés tels quels : 125 et 5 plis)

# ---------------------------------------------------------------------------
# Quoi lancer
# ---------------------------------------------------------------------------
RUN = {
    "Comparaison cellules": True,   # étape 1 : RNN simple vs LSTM vs GRU (validation croisée)
    "Recherche grille":     True,   # étape 2 : hyperparamètres de la meilleure cellule
    "Recherche fine":       True,   # étape 2b : grille plus fine autour du gagnant de l'étape 2
    "Modèle final":         True,   # étape 3 : entraîner sur les 100 moteurs, évaluer sur le test
    "Comparer équipe":      True,   # refait linéaire / Ridge / SVR (code de l'équipe) pour le tableau final
}
ENREGISTRER = True                  # sauvegarder figures et tableaux dans results/rnn/
# Durée sur un CPU à 2 coeurs : étape 1 ≈ 5 min, étape 2 ≈ 30 min, étape 2b ≈ 30 min,
# étape 3 ≈ 2 min, comparaison équipe ≈ 5 min. Pour seulement refaire le modèle final et le
# tableau, mettre les étapes 1, 2 et 2b à False : les choix sont relus dans
# results/rnn/choix_hyperparametres.json.

# ---------------------------------------------------------------------------
# Hyperparamètres de départ (étape 1). Valeurs usuelles pour FD001 :
#   fenêtre de 30 cycles = le plus court moteur de test en a 31, donc aucun remplissage au test.
# ---------------------------------------------------------------------------
BASE = {
    "longueur":      30,     # W : nombre de cycles lus par le réseau
    "taille_cachee": 64,     # H : neurones (cellules) dans la couche récurrente
    "n_couches":     1,      # couches récurrentes empilées
    "dropout":       0.2,    # régularisation (S8)
    "lr":            1e-3,   # taux d'apprentissage d'Adam
}
CELLULES = ["RNN", "LSTM", "GRU"]
CELLULE_PAR_DEFAUT = "GRU"   # utilisée si l'étape 1 est désactivée (= gagnante de l'étape 1)

# Étape 2 : petite grille autour de BASE pour la cellule gagnante de l'étape 1
GRILLE = {
    "longueur":      [20, 30, 40],
    "taille_cachee": [32, 64],
    "n_couches":     [1, 2],
}

# Étape 2b : recherche fine autour du gagnant de l'étape 2 (W=40, H=64, 1 couche, dropout 0,2).
# W=40 était à la borne de la grille de l'étape 2 -> on teste des fenêtres plus longues,
# et on ajuste le dropout (régularisation). Les autres réglages restent ceux du gagnant.
GRILLE_FINE = {
    "longueur": [40, 50, 60],
    "dropout":  [0.1, 0.2, 0.3],
}

# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
ENTRAINEMENT = {
    "taille_lot":  256,      # mini-lots (S7)
    "max_epoques": 100,
    "patience":    10,       # arrêt précoce : stop si pas d'amélioration pendant 10 époques
}
FRACTION_ARRET = 0.15        # part des moteurs d'entraînement mis de côté pour l'arrêt précoce
GRAINES_FINALES = [0, 1, 2, 3, 4]   # le modèle final est entraîné 5 fois (graines différentes)
GRAINE = 0
N_THREADS = None             # coeurs CPU pour PyTorch ; None = tous les coeurs disponibles

# Figure « RUL prédite au fil des cycles » : nombre de moteurs de test affichés
# (on prend ceux observés le plus longtemps, pour bien voir l'évolution)
N_MOTEURS_TRAJECTOIRE = 4
