#!/bin/bash
# Formic V2 — archive d'export (mandat § 0 bis point 7) : rapports, grille, recette, results/, code de formic_v2/, journaux, manifestes,
# résultats scellés et par fenêtre, jeux de jetons du protocole et de la calibration. SANS le modèle BF16, sans paquets, sans caches du professeur.
# Usage : formic_v2/export_archive.sh  -> /workspace/export/formic_v2_export_<horodatage>.tar.gz (+ .sha256)
set -e
ts=$(date -u +%Y%m%dT%H%MZ); out=/workspace/export; mkdir -p $out
cd /workspace
tar -czf $out/formic_v2_export_$ts.tar.gz \
  --exclude='*/__pycache__' --exclude='*.so' \
  --exclude='work_v2/data/pq_*_teacher.pt' --exclude='work_v2/data/vision_quant_weights.pt' --exclude='work_v2/data/pools.json' \
  LUMEN_Q1_V3.1/formic_v2 work_v2/logs work_v2/sealed work_v2/perwin work_v2/data \
  $(ls work_v2/packages/*.json 2>/dev/null)
( cd $out && sha256sum formic_v2_export_$ts.tar.gz > formic_v2_export_$ts.tar.gz.sha256 )
ls -la $out | tail -n 4; cat $out/formic_v2_export_$ts.tar.gz.sha256
