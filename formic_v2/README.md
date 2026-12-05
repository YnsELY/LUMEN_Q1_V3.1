# Formic V2 — phase 1 : recette LUMEN pour Qwen4-35B-A3B

Campagne du 4–5 décembre 2026 (pod RunPod, 1 × RTX PRO 6000 Blackwell 96 Go), mandat `../PROMPT_AGENT_FORMIC_V2_QWEN4.md`.
Modèle : `Qwen/Qwen4-35B-A3B`, BF16, révision `849378c8db0d4537b7c6731738147378729d8920`. Aucun poids dans ce dossier.

## Par où commencer

| Document | Contenu |
|---|---|
| **`GRILLE_TAILLE_KL_VITESSE.md`** | la décision à prendre : taille du cœur → KL mesurée → ce qui tient et vitesse estimée par machine ; recommandation |
| `RAPPORT_FORMIC_V2_PHASE1.md` | ce qui a tourné, avec quels résultats ; limites ; budget ; ce qui reste à faire |
| `RECETTE_LUMEN_FORMIC_V2.md` | la recette retenue, ce qu'elle change par rapport à F1 et V1.5, comment la reproduire |
| `ANALYSE_ARCHITECTURE_QWEN4.md` | l'architecture de Qwen4 au regard de LUMEN ; où la KL se perd ; pistes classées, puis leur bilan mesuré |
| `PLAN_ADAPTATION_LUMEN_V2.md` | le plan écrit avant toute variante |
| `results/decisions_log.md` | journal des décisions, des écarts et des erreurs corrigées, heure par heure |

## Suite du 5 décembre : paquet final (cœur 14 Go) et classement contre les GGUF publics

| Document | Contenu |
|---|---|
| **`COMPARAISON_GGUF_FORMIC_V2.md`** | le paquet final retenu par l'opérateur (cœur de 14 Go), sa KL sur le corpus (globale, prose, code, agentique) et le classement contre quatre GGUF publics mesurés sur le même corpus ; méthode et limites |
| `results/paquet_final_F14.json`, `results/paquet_final_F14_export.json` | octets réels, relectures, identité avec le point « 14 Go » de la grille, archives et SHA-256 |
| `results/classement_gguf.json`, `results/gguf_<nom>.json` | classement chiffré ; pour chaque GGUF : provenance, tailles, bits par famille, erreur relative par tenseur |

Code : `jobs/100_F14_paquet_final.py` (paquet), `jobs/101_assemble_paquet.py` (archives), `lab/gguf_fetch.py`, `lab/gguf_deq.py`,
`lab/gguf_load.py` (GGUF dans le graphe du professeur), `jobs/110_gguf_template.py` et `jobs/111_make_gguf_jobs.py` (un job par GGUF),
`jobs/120_classement_gguf.py` (tableaux). Les poids (paquet final, GGUF) ne sont pas dans le dépôt.

## Suite du 5 décembre (après-midi) : deux benchmarks publics face au BF16

| Document | Contenu |
|---|---|
| **`BENCHMARKS_PUBLICS_FORMIC_V2.md`** | BFCL v4 (3 641 questions à un tour) et EvalPlus (HumanEval+ et MBPP+, 542 problèmes), passés à l'identique par le BF16 et par le paquet final F14 relu depuis `coeur.tar` ; écarts appariés, méthode, limites |
| `results/bench_publics.json`, `results/bench_bfcl_detail_<modèle>.json` | scores par catégorie, écarts appariés (bootstrap, McNemar), résultat par question |
| `results/bench_chargement_F14.json`, `results/vitesse_pod.json` | contrôle du rechargement du paquet (246 sorties sur 246 identiques) ; vitesse de génération sur le pod |

Code : `lab/bench_gen.py` (génération par lots), `lab/bench_bfcl.py`, `lab/bench_evalplus.py` (adaptateurs), `lab/q4_load_pkg.py`
(paquet -> modèle), `jobs/140` à `jobs/144` (génération, notation, rapport), `jobs/130_vitesse_pod.py`.

## Suite du 5 décembre (fin d'après-midi) : début du portage du moteur (Formic Runtime) pour Formic V2

| Document | Contenu |
|---|---|
| **`moteur_q4/docs/PLAN_PORTAGE_QWEN4.md`** | état du portage, contrôles mesurés, ce qui reste à écrire (graphe natif CPU, CUDA, Metal), cibles de vitesse, commandes |
| `moteur_q4/` | fichiers à déposer dans `formic_runtime/` : `native/q4.inc`, `formic/q4/*.py`, `tools/q4_*.py` (voir `moteur_q4/LISEZMOI.md`) |
| `results/moteur_refs/` | sorties de référence du graphe PyTorch avec les poids du paquet (extrait ; jeu complet de 1,4 Go dans `/workspace/export/formic_v2_references_moteur/` sur le pod) |
| `results/moteur_q4_*.json` | lecteur, oracle couche par couche, indexeur QSA, chaîne complète, chargement natif, génération, émulation portable, vues FV2 |

Code du pod : `jobs/150_references_moteur.py`, `jobs/151_references_mtp.py`.

## Dossiers

* `lab/` : chargement du professeur, passe E8-LDLQ couche par couche (`q4_quant.py`), table PLE (`q4_ple.py`), évaluation P-Q
  (`q4_eval.py`), campagne (`q4_campaign.py`), appels d'outil, MTP, Vision, serveur de jobs. Dérivé de `formic_inkling/lab/`.
* `jobs/` : un script par étape, dans l'ordre de la campagne ; `050_vitesse.py` (mémoire et vitesse par machine), `061_grille.py`
  et `063_assemble_docs.py` (tableaux et assemblage de la grille et du rapport depuis `results/` et `docs_gabarits/`).
* `data/` : construction des calibrations, du protocole P-Q et des tâches d'appel d'outil.
* `codec/` : codec FE8 de V7 (inchangé) et export par lots.
* `results/` : tous les résultats bruts (JSON), l'environnement, les critères enregistrés, le verrou de sélection, les manifestes
  des paquets (taille et SHA-256 de chaque fichier).
* `pod_artifacts/` : journaux des jobs, résultats de confirmation scellés, KL par fenêtre.
* `docs_gabarits/` : texte de la grille et du rapport, avec des renvois aux résultats ; les nombres y sont insérés par
  `jobs/063_assemble_docs.py`.

## Régénérer la grille et le rapport

```bash
python -B jobs/063_assemble_docs.py R6p3b R10 R11 R14 R15 R18 R21 R23
```

Les paquets quantifiés ne sont pas conservés (un seul à la fois sur le disque du pod, supprimé après relecture). Les refaire :
`RECETTE_LUMEN_FORMIC_V2.md` § 5, environ 25 min de GPU par taille.
