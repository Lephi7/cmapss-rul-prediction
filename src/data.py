# 	Charger les fichiers NASA et calculer les cibles RUL
#   soit créer les valeurs que le modèle doit apprendre 
#   à prédire, donc le nombre de cycles restants avant la panne.
#   RUL = dernier cycle de ce moteur - cycle actuel
#   Par exemple si un moteur tombe en panne au cycle 200:
#   cycle actuel = 50, le RUL a predire = 150

# Chargement des données NASA C-MAPSS
# Compatible avec FD001, FD002, FD003 et FD004

from pathlib import Path
import pandas as pd

# Dossier contenant les quatre datasets
DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "data" / "raw"
)

# Noms des 26 colonnes des fichiers NASA
COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_data(dataset="FD001"):

    dataset_dir = DATA_DIR / dataset

    # Charger les données d'entraînement
    train = pd.read_csv(
        dataset_dir / f"train_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    # Charger les données de test
    test = pd.read_csv(
        dataset_dir / f"test_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    return train, test


def prepare_RUL(train, dataset="FD001"):

    dataset_dir = DATA_DIR / dataset

    # Dernier cycle de fonctionnement de chaque moteur
    last_cycle = (
        train.groupby("engine_id")["cycle"]
        .transform("max")
    )

    # Calcul de la RUL pour chaque cycle d'entraînement
    y_train = (last_cycle - train["cycle"]).rename("RUL")

    # Chargement des véritables RUL des moteurs de test
    y_test = pd.read_csv(
        dataset_dir / f"RUL_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    # Association des RUL aux identifiants des moteurs
    y_test.index = pd.Index(
        range(1, len(y_test) + 1),
        name="engine_id"
    )

    return y_train, y_test
