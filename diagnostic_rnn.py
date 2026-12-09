"""
Diagnostic (après tous les choix) : pourquoi la RMSE CV du RNN (11,55) est plus basse que sa RMSE test (15,41) ?

La RMSE CV porte sur TOUS les cycles des moteurs de validation (cible plafonnée à 125), la RMSE test
sur UN cycle par moteur (le dernier observé, vraie RUL). Ici, on évalue les modèles finaux sur tous
les cycles des moteurs de test, cible plafonnée, c.-à-d. mesurés comme la CV.
N'influence aucun choix : le modèle et les hyperparamètres sont déjà fixés (choix_hyperparametres.json).

Lancer depuis la racine : python diagnostic_rnn.py   (≈ 3 min ; sortie aussi dans results/rnn/diagnostic_cv_vs_test.txt)
Voir doc/rnn_demarche.md, section 13.
"""
import json

import numpy as np
from config import MODELES
from src.data import load_data, prepare_RUL
from src.sequences import ajuster_pretraitement, colonnes_mesures, fenetres_entrainement
from src.models.rnn import entrainer, predire
from src.models.linear import build_ridge_model
from src.models.svr import build_svr_model
from src.preprocessing import clip_rul
tr, te = load_data(); ytr, yte = prepare_RUL(tr); f = colonnes_mesures(tr)

# RUL réelle à chaque cycle de test = RUL finale + cycles restants avant la fin de l'observation
dern = te.groupby("engine_id")["cycle"].transform("max")
rul_te = te["engine_id"].map(yte["RUL"]) + (dern - te["cycle"])
c = json.load(open("results/rnn/choix_hyperparametres.json")); p = dict(c["params"]); W = p.pop("longueur")
prep = ajuster_pretraitement(tr, f)
X, y, _ = fenetres_entrainement(tr, ytr, f, prep, W, 125)
Xt, yt_cap, g = fenetres_entrainement(te, rul_te, f, prep, W, 125)   # une fenêtre par cycle de test
yt = np.asarray(rul_te.loc[te.sort_values(["engine_id","cycle"]).index])
preds = []
for s in [0,1,2,3,4]:
    r, _ = entrainer(X, y, None, None, 125, graine=s, epoques_fixes=c["epoques_finales"], taille_lot=256, **p)
    preds.append(predire(r, Xt, 125))
pe = np.mean(preds, axis=0)
rm = lambda a, b: float(np.sqrt(np.mean((a-b)**2)))
# contrôle : la dernière fenêtre de chaque moteur redonne la RMSE test de l'étape 3
last = np.r_[np.diff(g) != 0, True]
lignes = [f"Contrôle, RNN ensemble au dernier cycle : RMSE = {rm(pe[last], yt[last]):.2f} (étape 3 : 15.08)"]
lignes.append(f"RNN GRU ensemble  tous les cycles de test, cible plafonnée : {rm(pe, yt_cap):.2f} ; dernier cycle : {rm(pe[last], yt[last]):.2f}")
ts = te.sort_values(["engine_id","cycle"])
# Méthodes de l'équipe : paramètres de config.MODELES, variantes retenues par la CV (tableau_final.csv)
params = {nom: prm for nom, _, prm in MODELES}
for nom, mod in [("Ridge MinMax", build_ridge_model(**params["Ridge"], scaler="minmax")),
                 ("SVR ACP 95 %", build_svr_model(**params["SVR"], pca=0.95))]:
    mod.fit(tr[f], clip_rul(ytr, 125)); ph = mod.predict(ts[f])
    lignes.append(f"{nom:16s}  tous les cycles de test, cible plafonnée : {rm(ph, yt_cap):.2f} ; dernier cycle : {rm(ph[last], yt[last]):.2f}")
print("\n".join(lignes))
open("results/rnn/diagnostic_cv_vs_test.txt", "w", encoding="utf-8").write("\n".join(lignes) + "\n")
