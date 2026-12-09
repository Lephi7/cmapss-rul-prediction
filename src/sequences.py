# Transformer les mesures C-MAPSS en séquences pour le réseau récurrent (RNN).
#
# Pourquoi des séquences ?
#   La régression linéaire et le SVR regardent UN cycle à la fois (une ligne = un exemple).
#   Un réseau récurrent lit plutôt une suite de cycles (ex. les 30 derniers) et peut donc
#   voir la TENDANCE de dégradation, pas seulement l'état à un instant (S10, réseau récurrent).
#
# Une fenêtre = les W derniers cycles d'un moteur  ->  forme (W, nb_capteurs)
# Sa cible     = la RUL (plafonnée) au DERNIER cycle de la fenêtre.
#
#   cycles d'un moteur :  1 2 3 ... 28 29 30 31 32 ...
#   fenêtre au cycle 30 : [1 ............... 30]          -> RUL au cycle 30
#   fenêtre au cycle 31 :   [2 ............... 31]        -> RUL au cycle 31
#   ...  (on glisse d'un cycle à la fois jusqu'au dernier cycle du moteur)
#
# On crée une fenêtre qui se termine à CHAQUE cycle, y compris les W-1 premiers : pour eux,
# on complète le début en répétant la première mesure (« padding »). Conséquences :
#   - un exemple par ligne du fichier, exactement comme pour la régression linéaire et le SVR
#     (20 631 exemples d'entraînement) -> les RMSE de validation sont calculées sur les MÊMES
#     cycles pour toutes les méthodes et pour toutes les longueurs de fenêtre W testées ;
#   - le réseau apprend aussi à traiter des fenêtres complétées, ce qui arrive au test
#     quand un moteur a été observé moins de W cycles.
#
# Le prétraitement réutilise build_preprocessor() de l'équipe (src/preprocessing.py) :
# retrait des capteurs constants (VarianceThreshold) + standardisation (StandardScaler).
# Il est toujours AJUSTÉ sur les moteurs d'entraînement seulement, puis appliqué aux autres
# (sinon de l'information des moteurs de validation/test fuirait dans l'entraînement).

import numpy as np

from src.preprocessing import build_preprocessor, clip_rul


def colonnes_mesures(df):
    # Tout sauf l'identifiant du moteur et le numéro de cycle (même choix que main.py)
    return [c for c in df.columns if c not in ("engine_id", "cycle")]


def ajuster_pretraitement(train_df, features):
    # Retire les capteurs constants et standardise, en apprenant moyennes/écarts-types
    # UNIQUEMENT sur les lignes de train_df.
    prep = build_preprocessor()          # VarianceThreshold(1e-4) + StandardScaler
    prep.fit(train_df[features])
    return prep


def _mesures_par_moteur(df, features, prep):
    # Dictionnaire {engine_id: tableau (nb_cycles, nb_capteurs_gardés)} trié par cycle
    df = df.sort_values(["engine_id", "cycle"])
    X = prep.transform(df[features])
    moteurs = df["engine_id"].to_numpy()
    return {m: X[moteurs == m] for m in np.unique(moteurs)}


def _remplir_debut(x, longueur):
    # Si un moteur a moins de `longueur` cycles, on répète sa première mesure au début
    # (« padding »). Le moteur est alors supposé stable avant le début de l'observation.
    manque = longueur - len(x)
    if manque <= 0:
        return x
    return np.vstack([np.repeat(x[:1], manque, axis=0), x])


def fenetres_entrainement(df, rul, features, prep, longueur, plafond):
    # Une fenêtre se terminant à chaque cycle de chaque moteur (padding pour les premiers cycles).
    # rul : RUL de chaque ligne de df (même index que df), plafonnée ensuite à `plafond`.
    # Retourne X (N, longueur, nb_capteurs), y (N,), moteur de chaque fenêtre (N,)
    rul = clip_rul(rul, plafond)
    df = df.assign(_rul=np.asarray(rul)).sort_values(["engine_id", "cycle"])
    par_moteur = _mesures_par_moteur(df, features, prep)

    X, y, groupes = [], [], []
    for moteur, x in par_moteur.items():
        r = df.loc[df["engine_id"] == moteur, "_rul"].to_numpy()
        n = len(x)
        x = _remplir_debut(x, longueur + n - 1)   # W-1 copies de la 1re mesure au début
        for i in range(n):                        # fenêtre se terminant au (i+1)e cycle réel
            X.append(x[i:i + longueur])
            y.append(r[i])
            groupes.append(moteur)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), np.asarray(groupes)


def derniere_fenetre(df, features, prep, longueur):
    # Une seule fenêtre par moteur : ses `longueur` derniers cycles.
    # C'est l'équivalent séquentiel de test.groupby("engine_id").last() dans main.py :
    # on prédit la RUL au moment où l'observation du moteur de test s'arrête.
    par_moteur = _mesures_par_moteur(df, features, prep)
    moteurs = sorted(par_moteur)
    X = [_remplir_debut(par_moteur[m], longueur)[-longueur:] for m in moteurs]
    return np.asarray(X, dtype=np.float32), np.asarray(moteurs)


def toutes_fenetres_moteur(df, moteur, features, prep, longueur):
    # Fenêtres se terminant à CHAQUE cycle d'un moteur (avec padding au début).
    # Sert à tracer la RUL prédite au fil du temps pour un moteur (figure de trajectoire).
    x = _mesures_par_moteur(df[df["engine_id"] == moteur], features, prep)[moteur]
    n = len(x)
    x = _remplir_debut(x, longueur + n - 1)
    X = [x[i:i + longueur] for i in range(n)]
    return np.asarray(X, dtype=np.float32)
