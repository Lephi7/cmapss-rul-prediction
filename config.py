"""
Ai coded, mais genre j'avais regrouper les parametres j'avais faite dans main ici.
Configuration du projet RUL C-MAPSS FD001.
 
Tout ce qu'on change souvent est ici : quoi lancer, quels graphiques, quelles variantes,
quels modèles et leurs hyperparamètres. main.py ne contient que la logique.
"""
 
from src.models.linear import build_linear_model, build_ridge_model
from functools import partial
from src.preprocessing import construire_avec_conditions

# from src.models.mlp import build_mlp_model
from src.models.svr import build_svr_model

# ---------------------------------------------------------------------------
# Données et validation
# ---------------------------------------------------------------------------
DATASET = "FD001"
PLAFOND = 125        # RUL max apprise : 125 = moteur sain, 0 = moteur en panne
N_FOLDS = 5          # nombre de plis de la validation croisée (GroupKFold par moteur)
PAS_VALIDATION = 4   # on garde 1 cycle sur PAS_VALIDATION pour la validation (vitesse)
 
# ---------------------------------------------------------------------------
# Quoi lancer (main.py fait un bloc "if RUN[...]" par entrée)
# ---------------------------------------------------------------------------
RUN = {
    "Régression linéaire": True,
    "Ridge": True,
    "Recherche SVR": False,
    "Recherche fine SVR": False,
    "SVR": True,
    "MLP": False,
    "RNN": True,             # réseau récurrent GRU (FD001) : modèle final, hyperparamètres de results/rnn/ (~2 min)
    "Recherche RNN": False,  # refait la recherche du RNN : étapes 1, 2 et 2b de config_rnn.py (lent, ~1 h)
    "Comparaison FD001-FD002": True,
    "Optimisation FD002": False,
    "Validation finale FD002": False,
}
 
# Graphiques à afficher / enregistrer
GRAPH = {
    "moteurs":       True,   # cycles et capteur des 3 premiers moteurs
    "resultats":     True,    # barres RMSE / MAE de chaque couple modèle | variante
    "predictions":   True,    # RUL prédite vs réelle du meilleur couple
    "recherche_svr": True,    # RMSE de validation selon C, gamma, epsilon
}
ENREGISTRER = True            # sauvegarder les figures dans results/figures
 
# ---------------------------------------------------------------------------
# Variantes de prétraitement : (nom, options du prétraitement, plafond de RUL)
# ---------------------------------------------------------------------------

VARIANTES_BASE = [
    ("Référence", {}, None),
    (f"RUL plafonnée ({PLAFOND})", {}, PLAFOND),
    ("MinMax", {"scaler": "minmax"}, PLAFOND),
    ("KBest (k=10)", {"k": 10}, PLAFOND),
    ("ACP 95 %", {"pca": 0.95}, PLAFOND),
    ("ACP 95 % + blanchiment",
     {"pca": 0.95, "whiten": True}, PLAFOND),
]


def variantes_pour(dataset):

    variantes = list(VARIANTES_BASE)

    if dataset in ("FD002", "FD004"):
        variantes += [
            (
                "Normalisation par condition",
                {"par_condition": True},
                PLAFOND
            ),
            (
                "Normalisation par condition + ACP 95 %",
                {"par_condition": True, "pca": 0.95},
                PLAFOND
            ),
        ]

    return variantes


VARIANTES = variantes_pour(DATASET)


# Optimisation des hyperparamètres FD002

ALPHAS_FD002 = [0.1, 1, 10, 100, 1000]

GRILLE_FD002 = {
    "C": [3, 12, 48],
    "gamma": [0.01, 0.04, 0.1],
    "epsilon": [5, 9]
}

FINALISTES_RIDGE_FD002 = [10, 100]

FINALISTES_SVR_FD002 = [
    (12, 0.04, 9),
    (48, 0.04, 9),
    (48, 0.01, 9)
]

# ---------------------------------------------------------------------------
# Modèles : (nom, fonction qui construit le pipeline, hyperparamètres)
# Pour désactiver un modèle, mettre False dans RUN (ne pas commenter la ligne).
# Les noms sont les mêmes que dans RUN.
# ---------------------------------------------------------------------------

MODELES = [
    (
        "Régression linéaire",
        partial(construire_avec_conditions, build_linear_model),
        {}
    ),
    (
        "Ridge",
        partial(construire_avec_conditions, build_ridge_model),
        {"alpha": 10.0}
    ),
    (
        "SVR",
        partial(construire_avec_conditions, build_svr_model),
        {
            "kernel": "rbf",
            "C": 12,
            "gamma": 0.04,
            "epsilon": 9
        }
    ),
] 
# ---------------------------------------------------------------------------
# Grilles pour la recherche des hyperparamètres du SVR (une par noyau)
# Après la recherche, recopier les meilleurs paramètres dans MODELES ci-dessus.
# ---------------------------------------------------------------------------
GRILLES_SVR = {
    "RBF":      {
        "svr__kernel": ["rbf"], 
        "svr__C": [1, 10, 100],
        "svr__gamma": ["scale", 0.01, 0.1], 
        "svr__epsilon": [5, 10]},
    "Linéaire": {
        "svr__kernel": ["linear"],
        "svr__C": [0.1, 1, 10], 
        "svr__epsilon": [5, 10]},
    "Poly":     {
        "svr__kernel": ["poly"], 
        "svr__degree": [2, 3], 
        "svr__C": [0.1, 1, 10],
        "svr__gamma": ["scale", 0.01], 
        "svr__coef0": [0, 1], 
        "svr__epsilon": [10]},
    "Sigmoïde": {
        "svr__kernel": ["sigmoid"], 
        "svr__C": [1, 10, 100],
        "svr__gamma": ["scale", 0.01, 0.001], 
        "svr__coef0": [-1, 0, 1], 
        "svr__epsilon": [10]},
}

# Recherche fine autour du gagnant (RBF C=10, eps=10, gamma=scale)
GRILLE_MEILLEUR_SVR_FINE = {
    "svr__kernel":  ["rbf"],
    "svr__C":       [6, 8, 10, 12, 15, 20],
    "svr__gamma":   ["scale", 0.02, 0.03, 0.04, 0.05, 0.07],
    "svr__epsilon": [8, 9, 10, 11, 12, 13],
}
 
# Kernel : forme de la frontiere
# C : Penalite des erreurs, grand C = colle aux donnees (surapprentissage), petit C = plus lisse
# epsilon : tube de tolerance autours de la prediction, Erreur < ε = ignorée. Grand ε = moins de vecteurs de support, plus rapide, moins précis

# RBF -> exp(-γ‖x−x'‖²)
    # gamma : portee influence chaque points, grand γ = surapprentissage, trop petit = lisse trop, "scale" = 1 / (n_features × variance)

# Linéaire -> ⟨x, x'⟩
    # pas de gamma, seulement C et epsilon, equivalent a une regression lineaire robuste (ignore erreurs < ε)

# Poly -> (γ⟨x,x'⟩ + coef0)^degree
    # degree : ordre du polynome, 2 = quadratique, 3 = cubique, plus haut = plus flexible mais surapprentissage
    # gamma : echelle du produit scalaire
    # coef0 : terme constant, 0 = seulement termes de degre exact, 1 = inclut aussi degres inferieurs

# Sigmoïde -> tanh(γ⟨x,x'⟩ + coef0)
    # gamma : pente du tanh, coef0 : decalage
    # pas toujours un vrai noyau (pas toujours PSD), donc instable, resultat varie beaucoup selon gamma et coef0