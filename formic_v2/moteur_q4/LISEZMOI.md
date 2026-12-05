# Formic V2 dans Formic Runtime — fichiers du portage (5 décembre 2026)

Ces fichiers s'ajoutent au moteur existant (`formic_runtime/`, archive `SAUVEGARDE_formic_mac_20261205.tar.gz`), aux mêmes chemins.
Rien du moteur n'est remplacé ; une seule ligne est ajoutée à `native/formic_core.cpp`.

| Fichier | Rôle |
|---|---|
| `native/q4.inc` | modèle Qwen4 dans le cœur C++ : configuration, couches, chargeur du paquet (`fm_q4_load`, `fm_q4_free`, `fm_q4_info`) |
| `native/formic_core.cpp.patch` | la ligne `#include "q4.inc"` à ajouter après `#include "ink.inc"` |
| `formic/q4/pkg.py` | lecteur du paquet Formic V2 (dossier `coeur/`) |
| `formic/q4/ref.py` | oracle NumPy du graphe texte de Qwen4 (spécification du graphe natif), sessions jeton par jeton |
| `formic/q4/native.py` | liaison ctypes ; `Q4Engine` : le graphe de l'oracle avec tous les linéaires E8 calculés par le cœur |
| `formic/q4/ple_table.py` | table PLE : décodage des 128 fragments vers un fichier de codes en largeur fixe, lecture des lignes |
| `formic/q4/prepare.py` | cache : index et vues FV2 vérifiées ligne à ligne |
| `tools/q4_test_*.py`, `tools/q4_generate.py` | contrôles contre les sorties de référence PyTorch (`formic_v2/results/moteur_refs/`, jeu complet à côté du paquet) |
| `docs/PLAN_PORTAGE_QWEN4.md` | **état, résultats mesurés, ce qui reste à écrire, commandes** : à lire en premier |

État en une phrase : le moteur ouvre le paquet et génère le même texte que PyTorch, mais le graphe tourne encore en Python au-dessus
des noyaux natifs (lent) ; le graphe natif CPU, les noyaux CUDA et Metal, et donc la vitesse, restent à écrire.
