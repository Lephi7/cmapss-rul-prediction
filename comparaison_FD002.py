"""Figures récapitulatives C-MAPSS à partir des résultats déjà obtenus.

Les valeurs sont transcrites des sorties du terminal, pas recalculées.
Exécuter depuis la racine du dépôt : python comparaison_FD002.py
"""
from pathlib import Path
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parent / 'results' / 'figures' / 'comparaison_FD002'
DEST.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.axisbelow': True,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white'})
BLEU, GRIS, VERT = '#286087', '#9aabba', '#00806e'
METRIQUES = ['RMSE CV', 'RMSE test', 'MAE test', 'RMSE plafonnée', 'RMSE critique']

# Meilleure variante SVR par validation pour FD001 (ACP) et FD002
# (RUL plafonnée, puis normalisation par condition sans ACP).
# RMSE CV : cibles de validation plafonnées à 125; RMSE critique : RUL vraie < 50.
svr = pd.DataFrame([
    ['FD001 — ACP 95 %', 18.47, 18.48, 13.15, 17.67, 15.14],
    ['FD002 — sans normalisation par condition', 22.57, 33.18, 24.83, 21.88, 24.16],
    ['FD002 — avec normalisation par condition', 19.591781, 28.68, 20.34, 17.39, 14.15],
], columns=['Configuration', *METRIQUES]).set_index('Configuration')

# FD002 : mêmes hyperparamètres, même plafond (125), avec/sans prétraitement.
normalisation = pd.DataFrame([
    ['Régression linéaire', 'Sans', 22.03, 32.56, 24.27, 21.31, 21.76],
    ['Régression linéaire', 'Avec', 21.87, 32.55, 24.13, 21.16, 21.40],
    ['Ridge', 'Sans', 22.38, 32.72, 24.43, 21.39, 22.34],
    ['Ridge', 'Avec', 21.87, 32.55, 24.13, 21.16, 21.40],
    ['SVR', 'Sans', 22.57, 33.18, 24.83, 21.88, 24.16],
    ['SVR', 'Avec', 19.59, 28.68, 20.34, 17.39, 14.15],
], columns=['Modèle', 'Normalisation par condition', *METRIQUES])

# Recherche préliminaire : GroupKFold (5 plis), une ligne sur quatre.
ridge = pd.DataFrame({'alpha': [.1, 1, 10, 100, 1000],
                      'RMSE CV': [21.874666, 21.874650, 21.874510, 21.874082, 21.907420]})
combinaisons = list(product([3, 12, 48], [.01, .04, .1], [5, 9]))
recherche = pd.DataFrame(combinaisons, columns=['C', 'gamma', 'epsilon'])
recherche['RMSE CV'] = [20.201720,20.185201,20.040821,20.002177,20.824300,20.866206,
                        20.002917,19.974309,19.808531,19.712594,20.312749,20.219005,
                        19.849489,19.804798,19.880420,19.773193,20.596121,20.493088]
# Confirmation sur tous les cycles (pas=1) : ne pas mélanger avec la recherche préliminaire.
final_svr = pd.DataFrame([[12,.04,9,19.591781], [48,.04,9,19.622236],
                          [48,.01,9,19.673330]], columns=['C','gamma','epsilon','RMSE CV'])
final_ridge = pd.DataFrame({'alpha':[10,100], 'RMSE CV':[21.867603,21.867529]})

# Sauvegarde des tableaux sources, avec les précisions disponibles.
for nom, table in [('svr_comparaison',svr.reset_index()),('normalisation',normalisation),
                   ('ridge_recherche_pas4',ridge),('svr_recherche_pas4',recherche),
                   ('ridge_validation_pas1',final_ridge),('svr_validation_pas1',final_svr)]:
    table.to_csv(DEST / f'{nom}.csv', index=False, encoding='utf-8-sig')


def sauver(fig, nom):
    path = DEST / f'{nom}.png'
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Graphique enregistré : {path}')


def barres(ax, x, valeurs, largeur, label, couleur):
    b = ax.bar(x, valeurs, largeur, label=label, color=couleur)
    ax.bar_label(b, fmt='%.2f', padding=3, fontsize=9)
    return b


# 1. Comparaison des trois configurations SVR.
fig, ax = plt.subplots(figsize=(12,6), layout='constrained')
x = np.arange(len(METRIQUES))
for i, (nom, valeurs) in enumerate(svr.iterrows()):
    barres(ax, x+(i-1)*.25, valeurs.to_numpy(), .24, nom, [BLEU,GRIS,VERT][i])
ax.set_xticks(x, ['RMSE\nvalidation', 'RMSE\ntest', 'MAE\ntest', 'RMSE\nplafonnée', 'RMSE\ncritique'])
ax.set_ylim(0, 43); ax.set_ylabel('Erreur (cycles)')
ax.set_title('C-MAPSS — Comparaison des performances du SVR', loc='left', fontweight='bold')
ax.legend(loc='upper center', ncol=1, frameon=False, fontsize=9)
ax.grid(axis='y', alpha=.2)
sauver(fig,'01_comparaison_svr_FD001_FD002')

# 2. Effet du prétraitement sur les trois modèles, RMSE test.
fig, ax = plt.subplots(figsize=(9,5), layout='constrained')
modeles = ['Régression linéaire','Ridge','SVR']
x = np.arange(3)
for i, (etat, couleur) in enumerate([('Sans',BLEU),('Avec',VERT)]):
    v = normalisation[normalisation['Normalisation par condition']==etat].set_index('Modèle').loc[modeles,'RMSE test']
    barres(ax, x+(i-.5)*.34, v, .33, f'{etat} normalisation par condition', couleur)
ax.set_xticks(x, modeles); ax.set_ylim(0,42); ax.set_ylabel('RMSE test (cycles)')
ax.set_title('FD002 — Effet de la normalisation par condition',loc='left',fontweight='bold')
ax.legend(frameon=False, loc='upper center'); ax.grid(axis='y',alpha=.2)
sauver(fig,'02_effet_normalisation')

# 3. Ridge : écart par rapport au minimum (rend visibles les très faibles écarts).
fig, ax = plt.subplots(figsize=(8,5), layout='constrained')
delta = ridge['RMSE CV'] - ridge['RMSE CV'].min()
ax.plot(ridge['alpha'], delta, 'o-',color=BLEU)
ax.scatter(100,0,color=VERT,s=70,zorder=3,label='Minimum de la grille')
ax.set_xscale('log'); ax.set_xticks(ridge['alpha'], ['0,1','1','10','100','1 000'])
ax.set_xlabel('Alpha'); ax.set_ylabel('Écart au meilleur RMSE CV (cycles)')
ax.set_title('FD002 — Sensibilité de Ridge à la régularisation',loc='left',fontweight='bold')
ax.text(.02,.86,'Validation : 5 plis, une ligne sur quatre\nRMSE minimal : 21,874082 cycles (alpha = 100)',transform=ax.transAxes,fontsize=10)
ax.grid(alpha=.2)
sauver(fig,'03_optimisation_ridge')

# 4. Profils SVR : tous les essais et meilleur score conditionnel pour chaque valeur.
fig, axes = plt.subplots(1,3,figsize=(12,4.6),sharey=True,layout='constrained')
for ax, param, label in zip(axes,['C','gamma','epsilon'],['C','Gamma','Epsilon']):
    vals = sorted(recherche[param].unique())
    minimums = []
    for i,v in enumerate(vals):
        essais = recherche.loc[recherche[param]==v,'RMSE CV']
        ax.scatter(np.full(len(essais),i),essais,color=GRIS,alpha=.65,s=24)
        minimums.append(essais.min())
    ax.plot(range(len(vals)),minimums,'o-',color=BLEU,label='Meilleur par valeur')
    j = int(np.argmin(minimums))
    ax.scatter(j,minimums[j],s=65,color=VERT,zorder=4)
    ax.set_xticks(range(len(vals)),[f'{v:g}'.replace('.',',') for v in vals]); ax.set_xlabel(label)
    ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('RMSE CV (cycles)')
fig.suptitle('FD002 — Recherche préliminaire du SVR RBF (18 essais, pas = 4)',fontweight='bold')
sauver(fig,'04_optimisation_svr')

# 5. Zone critique : RUL réelle inférieure à 50 cycles.
fig,ax=plt.subplots(figsize=(9,5),layout='constrained')