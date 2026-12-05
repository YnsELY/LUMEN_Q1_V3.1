#!/bin/bash
# Formic V2 — copie dans pod_artifacts/ les fichiers du pod à archiver avec le dépôt : journaux des jobs, résultats de confirmation
# scellés (JSON) de toutes les variantes, KL par fenêtre (sélection et confirmation) du témoin et des tailles de la grille.
# Aucun poids, aucun contenu de jeu de données. Usage : pod_artifacts/collecte.sh R6p3b R10 R11 R14 R15 R18 R21 R23
set -e
W=/workspace/work_v2; D=/workspace/LUMEN_Q1_V3.1/formic_v2/pod_artifacts; mkdir -p $D/logs $D/sealed $D/perwin
cp $W/logs/*.log $D/logs/
cp $W/sealed/pq_conf_*.json $D/sealed/
for v in T0 R6p3 "$@"; do
  [ -f $W/perwin/dev_$v.pt ] && cp $W/perwin/dev_$v.pt $D/perwin/
  [ -f $W/sealed/perwin_conf_$v.pt ] && cp $W/sealed/perwin_conf_$v.pt $D/sealed/
done
du -sh $D/logs $D/sealed $D/perwin
