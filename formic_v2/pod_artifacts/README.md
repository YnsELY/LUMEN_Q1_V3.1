# Artefacts du pod — Formic V2 (4–5 décembre 2026)

Copies de fichiers produits sur le pod hors du dépôt (`/workspace/work_v2/`), pour archivage. Aucun poids de modèle.

* `logs/` : journaux du serveur de laboratoire et de chaque job (`NNN_nom.log`).
* `sealed/pq_conf_<VID>.json` : résultats de confirmation (P-Q conf) de chaque variante, écrits scellés pendant la campagne. Seuls ceux
  des finalistes gelés (`T0`, `R11`) puis des tailles de la grille ont été lus, après `results/selection.lock.json`.
* `sealed/perwin_conf_<VID>.pt`, `perwin/dev_<VID>.pt` : KL par position et par fenêtre (FP16), étiquettes de segment, pour refaire
  les intervalles de confiance ; fournis pour le témoin, la recette et les tailles de la grille.

* `collecte.sh` : le script qui a fait ces copies.

Les résultats de confirmation des variantes non retenues (V*) et de la première passe à 6,3 Go (`R6p3`, hors grille : tête écrasée,
refaite sous le nom `R6p3b`) sont archivés mais **n'ont pas été lus**.

Ne sont pas dans le dépôt : le modèle BF16, les paquets quantifiés (un seul à la fois sur le disque du pod, supprimé après relecture ;
manifestes dans `results/manifests/`), les jeux de jetons du protocole et de la calibration et les sessions écrites par le professeur
(contenu de jeux de données tiers ; reconstruisibles par `data/`, et présents dans l'archive d'export du pod).
