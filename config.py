"""Configuration du projet RUL C-MAPSS FD001.
 
Tout ce qu'on change souvent est ici : quoi lancer, quels graphiques, quelles variantes,
quels modèles et leurs hyperparamètres. main.py ne contient que la logique.
"""
 
from src.models.linear import build_linear_model, build_ridge_model

# from src.models.mlp import build_mlp_model
from src.models.svr import build_svr_model

# ---------------------------------------------------------------------------
# Données et validation
# ---------------------------------------------------------------------------
PLAFOND = 125        # RUL max apprise : 125 = moteur sain, 0 = moteur en panne
N_FOLDS = 5          # nombre de plis de la validation croisée (GroupKFold par moteur)
PAS_VALIDATION = 4   # on garde 1 cycle sur PAS_VALIDATION pour la validation (vitesse)
 
# ---------------------------------------------------------------------------
# Quoi lancer (main.py fait un bloc "if RUN[...]" par entrée)
# ---------------------------------------------------------------------------
RUN = {
    "Régression linéaire": True,
    "Ridge":               True,
    "Recherche SVR":       True ,   # recherche en grille des hyperparamètres du SVR (lent)
    "SVR":                 True,    # SVR avec les meilleurs paramètres (MODELES plus bas)
    "MLP":                 True,
}
 
# Graphiques à afficher / enregistrer
GRAPH = {
    "moteurs":       False,   # cycles et capteur des 3 premiers moteurs
    "resultats":     True,    # barres RMSE / MAE de chaque couple modèle | variante
    "predictions":   True,    # RUL prédite vs réelle du meilleur couple
    "recherche_svr": True,    # RMSE de validation selon C, gamma, epsilon
}
ENREGISTRER = True            # sauvegarder les figures dans results/figures
 
# ---------------------------------------------------------------------------
# Variantes de prétraitement : (nom, options du prétraitement, plafond de RUL)
# ---------------------------------------------------------------------------
VARIANTES = [
    ("Référence",              {},                            None),
    ("RUL plafonnée (125)",    {},                            PLAFOND),
    ("MinMax",                 {"scaler": "minmax"},          PLAFOND),
    ("KBest (k=10)",           {"k": 10},                     PLAFOND),
    ("ACP 95 %",               {"pca": 0.95},                 PLAFOND),
    ("ACP 95 % + blanchiment", {"pca": 0.95, "whiten": True}, PLAFOND),
]
 
# ---------------------------------------------------------------------------
# Modèles : (nom, fonction qui construit le pipeline, hyperparamètres)
# Pour désactiver un modèle, mettre False dans RUN (ne pas commenter la ligne).
# Les noms sont les mêmes que dans RUN.
# ---------------------------------------------------------------------------
MODELES = [
    ("Régression linéaire", build_linear_model, {}),
    ("Ridge",               build_ridge_model,  {"alpha": 10.0}),
    ("SVR",                 build_svr_model,    {"kernel": "rbf", "C": 10, "gamma": "scale", "epsilon": 10}),
    #("MLP",                 build_mlp_model,    {"couches": (64, 32), "alpha": 1e-3}),
]
 
# ---------------------------------------------------------------------------
# Grilles pour la recherche des hyperparamètres du SVR (une par noyau)
# Après la recherche, recopier les meilleurs paramètres dans MODELES ci-dessus.
# ---------------------------------------------------------------------------
GRILLES_SVR = {
    "RBF":      {"svr__kernel": ["rbf"], "svr__C": [1, 10, 100],
                 "svr__gamma": ["scale", 0.01, 0.1], "svr__epsilon": [5, 10]},
    "Linéaire": {"svr__kernel": ["linear"], "svr__C": [0.1, 1, 10], "svr__epsilon": [5, 10]},
    "Poly":     {"svr__kernel": ["poly"], "svr__degree": [2, 3], "svr__C": [0.1, 1, 10],
                 "svr__gamma": ["scale", 0.01], "svr__coef0": [0, 1], "svr__epsilon": [10]},
    "Sigmoïde": {"svr__kernel": ["sigmoid"], "svr__C": [1, 10, 100],
                 "svr__gamma": ["scale", 0.01, 0.001], "svr__coef0": [-1, 0, 1], "svr__epsilon": [10]},
}
 
