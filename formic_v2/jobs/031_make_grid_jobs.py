"""Formic V2 — instancie le gabarit 030_R_template.py pour chaque taille de la grille (phase D). Usage : python -B 031_make_grid_jobs.py
Tailles choisies pour encadrer les seuils des machines du mandat § 7.2 (mémoire hors poids estimée : 0,95 Go à 4 k jetons, 1,55 Go à 32 k ;
0,5 Go réservés à l'affichage sur une carte de bureau).
Les six premières tailles ont été choisies avec des seuils calculés en Go décimaux (cartes de 12 Go : 10,55 Go ; de 16 Go : 14,55 Go ;
3090 : 21,95 Go). La mémoire des cartes et des Mac est en Gio : les seuils corrigés (jobs/050_vitesse.py, 5 décembre 04:20 UTC) sont,
à 4 k / 32 k jetons : cartes de 8 Gio 7,14 / 6,53 Go ; 12 Gio 11,44 / 10,83 Go ; 16 Gio 15,73 / 15,12 Go ; 3090 24,32 / 23,71 Go ;
MacBook Air M3 24 Gio 16,23 / 15,62 Go ; Mac 16 Gio 10,50 / 9,90 Go. D'où le point ajouté à 15,0 Go (le plus gros cœur qui tient à 32 k
jetons sur les cartes de 16 Gio et sur le MacBook Air M3) et le point à 23,0 Go (RTX 3090 à 32 k jetons, marge 0,7 Go) ; le point à
8,5 Go n'a pas été lancé.
  6,3 Go  : cartes de 8 Gio            10,0 et 11,03 Go : cartes de 12 Gio (32 k / ~20 k jetons), Mac 16 Gio (10,0 à 4 k)
  14,0 et 15,0 Go : cartes de 16 Gio, MacBook Air M3 24 Gio      18,0, 21,0 et 23,0 Go : RTX 3090"""
import os
J = "/workspace/LUMEN_Q1_V3.1/formic_v2/jobs"; t = open(J + "/030_R_template.py").read()
for name, size, vid, full in (("032_R11", None, "R11", True), ("033_R10", 10.0, "R10", False), ("034_R14", 14.0, "R14", False), ("035_R21", 21.0, "R21", False),
                              ("036_R18", 18.0, "R18", False), ("037_R6p3", 6.3, "R6p3", False), ("038_R8p5", 8.5, "R8p5", False), ("038b_R15", 15.0, "R15", False), ("038d_R23", 23.0, "R23", False)):
    if os.path.exists(f"{J}/{name}.py"): continue          # ne réécrit pas un job déjà exécuté
    open(f"{J}/{name}.py", "w").write(f"SIZE_GB = {size!r}; VID = {vid!r}; FULL = {full!r}\n" + t)
print("jobs de grille écrits")
