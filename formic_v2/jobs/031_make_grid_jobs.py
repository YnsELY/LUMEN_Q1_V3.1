"""Formic V2 — instancie le gabarit 030_R_template.py pour chaque taille de la grille (phase D). Usage : python -B 031_make_grid_jobs.py
Tailles choisies pour encadrer les seuils des machines du mandat § 7.2 (mémoire hors poids estimée : 0,95 Go à 4 k jetons, 1,55 Go à 32 k ;
0,5 Go réservés à l'affichage sur une carte de bureau) :
  6,3 Go  : cartes de 8 Go (limite 6,55 Go à 4 k)            10,0 Go : cartes de 12 Go (limite 10,55 Go à 4 k, 9,95 Go à 32 k)
  8,5 Go  : MacBook 16 Go, cartes de 12 Go à 32 k           11,03 Go : taille de référence de la phase C
  14,0 Go : cartes de 16 Go (limite 14,55 Go), MacBook Air M3 24 Go   18,0 et 21,0 Go : RTX 3090 24 Go (limite 21,95 Go à 32 k)"""
import os
J = "/workspace/LUMEN_Q1_V3.1/formic_v2/jobs"; t = open(J + "/030_R_template.py").read()
for name, size, vid, full in (("032_R11", None, "R11", True), ("033_R10", 10.0, "R10", False), ("034_R14", 14.0, "R14", False), ("035_R21", 21.0, "R21", False),
                              ("036_R18", 18.0, "R18", False), ("037_R6p3", 6.3, "R6p3", False), ("038_R8p5", 8.5, "R8p5", False)):
    open(f"{J}/{name}.py", "w").write(f"SIZE_GB = {size!r}; VID = {vid!r}; FULL = {full!r}\n" + t)
print("jobs de grille écrits")
