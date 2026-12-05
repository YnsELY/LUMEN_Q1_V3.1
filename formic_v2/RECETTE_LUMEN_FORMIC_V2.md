# Recette retenue — LUMEN « Formic V2 » pour Qwen4-35B-A3B (phase 1 : recette R)

**5 décembre 2026.** Recette de quantification arrêtée à l'issue de la phase C du mandat `PROMPT_AGENT_FORMIC_V2_QWEN4.md` pour
`Qwen/Qwen4-35B-A3B` (révision `849378c8db0d4537b7c6731738147378729d8920`, BF16, Apache-2.0). Statut : **expérimentale**. Elle
produit des paquets réels, relus depuis leurs fichiers et évalués ; elle n'a pas de moteur d'inférence et n'est jugée que sur la
fidélité des logits et sur un contrôle de format des appels d'outil. **La taille cible n'est pas choisie** : voir
`GRILLE_TAILLE_KL_VITESSE.md`. Résultats et preuves : `RAPPORT_FORMIC_V2_PHASE1.md`, `results/`.

> Vocabulaire : **mesuré** (cette campagne, fichiers bruts dans `results/`), **publié** (par un tiers, non reproduit), **estimé**,
> **non testé**. KL et accord top-1 ne sont pas des pourcentages de capacités.

## 1. La recette en une page

| Élément | Valeur retenue | Code |
|---|---|---|
| Professeur | BF16 publié, graphe natif de Transformers 5.26.0 (`Qwen4MoeForConditionalGeneration`), sans noyaux du Hub | `lab/q4_model.py` |
| Architecture | **inchangée** (40 couches : 30 Gated DeltaNet + 10 QSA, MoE 256 × 8 + expert partagé, 4 flux résiduels, table PLE, MTP, Vision) ; aucune rotation, aucun biais ajouté | — |
| Quantifieur | réseau **E8**, codes doublés, poids décodé = code × pas / 2, décodé canonique `bf16(f32(U) · (f32(pas) / 2))` | `lab/formic_q.py` |
| Pas | un pas **FP16 par ligne** = multiplicateur × RMS de la ligne ; le pas de calcul est exactement le pas FP16 écrit dans le fichier | `lab/q4_quant.py : _row_steps_fp16` |
| Compensation | **LDLQ par blocs de 8 colonnes**, 7 candidats, amortissement 1 % de la diagonale moyenne ; experts traités par lots de 32 | `ldl_prepare_batched`, `ldlq_rows_batched` |
| Objectif et ordre | erreur de sortie locale, symétrique, entrées de l'**élève**, **couche par couche** ; dans une couche : [PLE] → connexion hyper de l'attention (`down` puis `up`) → projections d'entrée du bloc (même Gram) → projection de sortie → connexion hyper du MoE → `gate_up` des experts et `gate` / `up` de l'expert partagé → `down` des experts et du partagé ; puis connexion hyper finale et tête | `layer_pass`, `run_pass` |
| Experts routés (20 480 matrices) | Gram **par expert**, non pondéré, sur les jetons que le routeur de l'élève lui envoie ; seuil n_min = 4 × dimension d'entrée (8 192 pour `gate_up`, 2 048 pour `down`), sinon E8 au plus proche | `q_experts` |
| **Multiplicateurs par famille** | experts routés **m** ; DeltaNet (`in_proj_qkv`, `in_proj_z`, `out_proj`), QSA (`q`, `k`, `v`, `o`), tête et expert partagé **m / 4** (+2 bits) ; `embed` **m / 2** (+1 bit) ; connexions hyper (`input_mix_weight_down` / `up`) **m / 16** (+4 bits) ; m est calé sur le budget de cœur, la tête absorbe le reliquat | `lab/q4_campaign.py : make_spec` |
| À la taille de référence (cœur 11,026 Go) | m = 0,915445 ; débits réels : experts 2,236 bpw, DeltaNet 4,124, QSA 4,112, expert partagé 4,141, tête 4,401, `embed` 3,192, connexions hyper 6,122 ; moyenne E8 2,395 bpw | `results/manifests/manifest_R11.json` |
| Connexions hyper | **quantifiées** en E8-LDLQ sur leurs entrées réelles : `hc_norm(état)` (8192, une position sur 4 pour le Gram) pour `down`, `silu(down / 4)` pour `up` | `_hc_stage` |
| `embed` | E8 au plus proche, sans rétroaction | `run_pass` |
| Tête | LDLQ sur le Gram des états finaux mélangés de l'élève | `run_pass` |
| Bit à bit en BF16 | routeurs, indexeur QSA, projections PLE (`key_proj`, `value_proj`), `in_proj_a` / `in_proj_b`, `block_inject_weight`, `shared_expert_gate`, normes, convolutions, `A_log`, `dt_bias` : 126 820 549 octets (63,3 M poids) | `run_pass` (petits tenseurs) |
| **Calibration** | **`cal_B`** : 793 documents × 2048 = 1 624 064 jetons. `cal_w` entière (640 documents : 35 % conversations, outils et raisonnement au gabarit de Qwen4, 20 % code, 15 % Wikipedia en, 15 % Wikipedia en 7 langues, 10 % MetaMathQA, 5 % FineWeb-Edu) **+ 153 documents agentiques** : 59 de trajectoires réelles d'agents de code (OpenHands, SWE-smith) et 94 de sessions **écrites par le BF16** avec outils simulés (agent de code, agent de recherche, contextes ToolACE et glaive, outils nombreux) | `data/build_data_v2.py`, `data/rebuild_traj_v2.py`, `jobs/009_teacher_gen_cal.py`, `data/build_cal_B_v2.py` |
| Table PLE | E8 au plus proche, **un pas FP16 pour toute la table** (pas de pas par ligne : toutes les lignes ont la même norme), 4 bits par défaut ; fichiers FE8 par fragment [1, lignes × 128] ; hors du cœur (RAM ou SSD) | `lab/q4_ple.py` |
| MTP | E8 au plus proche à 4 bpw visés (3,991 réels, 429 335 423 octets) ; routeur et normes bruts ; compté dans le cœur | `jobs/005_fixed_blocks.py` |
| Vision | E8 au plus proche à 5 bpw visés (4,995 réels, 279 380 734 octets) ; hors du cœur | idem |
| Apprentissage | **aucun** | — |
| Codec | FE8 de V7, inchangé, un fichier par matrice ; export par lots et manifeste fusionné | `codec/`, `codec/package_v2.py` |

## 2. Ce qui change par rapport à F1 (Qwen3.8-27B) et à Formic V1.5 (Inkling 2 Mini)

| Point | F1 | V1.5 | **Formic V2** | Raison (mesurée) |
|---|---|---|---|---|
| Passe | couche par couche | groupes de couches sur le vrai graphe | **couche par couche**, une couche à la fois sur le GPU, états de l'élève (N × 2048 × 8192) sur le GPU | pile sans boucle ; 96 Go de VRAM pour 71 Go de poids ; passe de 8,6 à 13,5 min |
| Entrées des linéaires | état résiduel normalisé | idem | **mélange 2048 des 4 flux** (sortie de la connexion hyper) | architecture |
| Connexions hyper | — | — (`gate_attn` en BF16) | **E8-LDLQ à +4 bits** | 37 % des octets lus par jeton en BF16 ; KL agentique −3,3 %, globale −7,1 % contre le témoin |
| Multiplicateurs | uniforme | experts / reste (+1 bit) | experts / denses (**+2 bits**) / `embed` (+1) / connexions hyper (+4) | sensibilité par poids 3,7 à 5,1 fois celle des experts ; +3 bits fait moins bien |
| Calibration | 409 600 jetons | 1 179 648 jetons | **1 624 064 jetons**, dont 153 documents de sessions d'agent (trajectoires réelles et sessions du professeur) | KL agentique −4,7 %, jetons écrits −11,3 % contre le témoin |
| Table PLE | — | — | pas global, quantification à la volée | architecture ; au plancher à 4 bits |
| Pas des lignes quasi nulles | plancher 6·10⁻⁸ | idem | plancher arrondi de nouveau en FP16 | relecture bit à bit |
| Petits tenseurs | FP16 | type du checkpoint | BF16 bit à bit | — |

## 3. Ce qui a été essayé (phase C, cœur ≈ 11,03 Go, sélection P-Q dev)

Rapport des KL − 1, IC à 95 % apparié par fenêtre. La règle enregistrée retient une variante si la KL agentique baisse au-delà de
l'IC sans que la KL globale se dégrade.

| Variante | Changement | Contre | KL agentique | Jetons écrits | KL globale | Décision |
|---|---|---|---:|---:|---:|---|
| V1-hc | connexions hyper en E8 à 3,2 bpw | T0 | −1,1 % [−2,1 ; −0,1] | −6,4 % [−11,0 ; −0,8] | −6,8 % [−7,7 ; −6,0] | dépassée par V1b |
| **V1b-hc6** | connexions hyper en E8 à 6,2 bpw | T0 | −3,3 % [−4,2 ; −2,6] | −8,7 % [−12,5 ; −4,2] | −7,1 % [−8,0 ; −6,1] | **retenue** |
| V2-cal | calibration `cal_A` (texte brut réduit + agentique) | T0 | −4,6 % [−5,5 ; −3,6] | −7,0 % [−12,0 ; −1,8] | −1,6 % [−2,4 ; −0,7] | dépassée par V2b |
| **V2b-calB** | calibration `cal_B` | T0 | −4,7 % [−5,6 ; −3,9] | −11,3 % [−16,4 ; −6,0] | −2,7 % [−3,5 ; −1,9] | **retenue** |
| V2c-calC | `cal_B` + 160 documents SWE-smith | V2b | −0,3 % [−1,0 ; +0,5] | +1,1 % [−3,7 ; +6,5] | +0,3 % [−0,5 ; +1,2] | égale, non retenue |
| **V3a-fam** | DeltaNet, QSA, tête, expert partagé à +2 bits | T0 | −3,2 % [−4,0 ; −2,4] | −5,1 % [−10,3 ; −0,1] | −4,1 % [−4,9 ; −3,2] | **retenue** |
| V3d-fam3 | les mêmes à +3 bits | V3a | +1,6 % [+0,5 ; +2,6] | +3,0 % [−1,8 ; +8,8] | +1,5 % [+0,5 ; +2,5] | écartée |
| V3b-tôt | experts des couches 0–9 à +0,4 bit, 20–39 à −0,25 | T0 | +1,3 % [+0,6 ; +2,2] | +9,2 % [+3,5 ; +14,7] | +7,6 % [+6,3 ; +8,8] | écartée |
| V3c-tard | experts des couches 0–9 à −0,4 bit, 20–39 à +0,25 | T0 | +1,6 % [+0,7 ; +2,4] | −5,2 % [−10,9 ; +0,2] | −1,4 % [−2,6 ; −0,3] | non retenue (monte la KL agentique) |
| V4-spec | lignes des jetons de contrôle de `embed` et de la tête au pas ÷ 4 | T0 | +0,5 % [−0,1 ; +1,1] | −3,3 % [−8,0 ; +2,4] | −1,0 % [−1,8 ; −0,3] | non retenue |
| V5a | Gram : jetons écrits × 3 (1,4 % des jetons de calibration étiquetés) | V2b | +0,4 % [−0,4 ; +1,2] | −1,2 % [−5,3 ; +2,9] | +0,3 % [−0,4 ; +1,0] | non retenue |
| V5b | Gram : réponses d'outil × 3 (11 % des jetons) | V2b | −0,6 % [−1,3 ; +0,1] | −0,4 % [−5,2 ; +4,2] | +0,2 % [−0,7 ; +1,0] | non retenue (sous le seuil) |
| V7 | Gram des experts pondéré par (poids de routage)² | V2b | −0,2 % [−0,8 ; +0,5] | −2,0 % [−6,5 ; +2,7] | −0,0 % [−0,8 ; +0,8] | non retenue |
| V8 | `embed` à +4 bits (~6 bpw) | T0 | +2,0 % [+1,1 ; +2,9] | +1,5 % [−3,2 ; +7,0] | +3,3 % [+2,5 ; +4,1] | écartée |
| **R** | V1b + V2b + V3a | T0 | **−11,6 %** [−12,6 ; −10,7] | **−25,3 %** [−29,6 ; −20,5] | **−13,7 %** [−14,6 ; −12,8] | **recette** |

Les variantes mesurées avant 23:50 UTC le 4 décembre recevaient 7,9 Mo de plus que T0 (0,071 % du cœur, placés dans la tête) ;
l'avantage correspondant contre T0 est estimé à −0,6 % de KL globale et −0,14 % de KL agentique. Les comparaisons entre variantes
et celles de la recette R ne sont pas concernées.

## 4. Résultat de la recette à la taille de référence (mesuré)

| Jeu | Modèle | Cœur réel (octets) | KL agentique [IC 95 %] | Jetons écrits | Jetons lus | KL globale [IC 95 %] | Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Sélection (dev, 150 fenêtres) | Témoin T0 | 11 018 563 229 | 1,081 [1,005 ; 1,151] | 0,0718 | 1,277 | 0,343 [0,325 ; 0,365] | 76,6 % |
| | **R** | 11 026 271 789 | **0,955** [0,882 ; 1,021] | **0,0536** | 1,131 | **0,296** [0,279 ; 0,316] | 78,5 % |
| **Confirmation** (scellée, 154 fenêtres, lue une fois après le gel) | Témoin T0 | idem | 1,154 [1,090 ; 1,214] | 0,0784 | 1,310 | 0,350 [0,331 ; 0,370] | 75,9 % |
| | **R** | idem | **1,018** [0,955 ; 1,078] | **0,0565** | 1,158 | **0,304** [0,287 ; 0,323] | 77,7 % |

R contre T0 en confirmation : KL agentique **−11,8 %** [−12,7 ; −10,9], jetons écrits **−28,0 %** [−32,7 ; −23,7], KL globale
**−13,1 %** [−13,9 ; −12,3] ; chaque domaine entre −12 % et −20 %. Fond de la KL agentique tout jeton (professeur contre lui-même,
bruit numérique) : 0,55 ; bruit numérique sur les jetons écrits : 0,015.

Agentique par segment, sélection (KL ; T0 → R) : texte du modèle 0,092 → 0,069 ; raisonnement 0,136 → 0,097 ; appels d'outil
0,026 → 0,019 ; utilisateur 0,954 → 0,803 ; déclarations d'outils 1,374 → 1,174 ; réponses d'outil 1,295 → 1,170 ; système
1,220 → 0,849 ; jetons spéciaux 0,840 → 0,693. Conversations existantes 1,080 → 0,945 ; sessions écrites par le BF16 1,082 → 0,969.

Appels d'outil (246 tâches, glouton) : qui se parsent 85,8 % (BF16 86,6 % ; T0 85,4 %), outil attendu 75,2 % (78,0 % ; 75,6 %),
valides 57,7 % (56,9 % ; 56,5 %), identiques à ceux du BF16 59,3 % (T0 61,0 %).

Paquet relu depuis ses fichiers : 20 894 matrices E8 et 477 petits tenseurs décodés, **0 différence** avec les poids évalués.
Passe : 807 s ; pic 76,1 Gio ; 464 experts sur 10 240 sous le seuil pour `gate_up`, 91 pour `down`.

## 4 bis. La recette aux autres tailles (phase D, mesuré)

Mêmes rapports de multiplicateurs à toutes les tailles ; seul `m` change, calé sur le budget de cœur. Débits **réels** des fichiers FE8
(bits par poids). KL sur la sélection P-Q dev : agentique / jetons écrits / globale. Chaque ligne est un paquet relu depuis ses
fichiers sans une différence (`results/manifests/manifest_R*.json`). Machines et vitesses : `GRILLE_TAILLE_KL_VITESSE.md`.

| Cœur en VRAM | m (experts) | Experts routés | DeltaNet | QSA | Expert partagé | Tête | `embed` | Connexions hyper | Moyenne E8 | KL agentique / écrits / globale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 6,30 Go | 2,185363 | 1,17 | 2,88 | 2,87 | 2,90 | 2,88 | 1,99 | 4,87 | 1,313 | 1,890 / 0,2650 / 1,028 |
| 10,00 Go | 1,089199 | 2,00 | 3,88 | 3,86 | 3,89 | 4,00 | 2,95 | 5,87 | 2,160 | 1,071 / 0,0663 / 0,361 |
| 11,03 Go | 0,915445 | 2,24 | 4,12 | 4,11 | 4,14 | 4,40 | 3,19 | 6,12 | 2,395 | 0,955 / 0,0536 / 0,296 |
| 14,00 Go | 0,562016 | 2,91 | 4,83 | 4,81 | 4,84 | 5,35 | 3,89 | 6,83 | 3,075 | 0,774 / 0,0319 / 0,196 |
| 15,00 Go | 0,478195 | 3,14 | 5,06 | 5,05 | 5,08 | 5,59 | 4,12 | 7,06 | 3,304 | 0,738 / 0,0260 / 0,177 |
| 18,00 Go | 0,296054 | 3,82 | 5,75 | 5,74 | 5,77 | 6,37 | 4,81 | 7,76 | 3,990 | 0,660 / 0,0181 / 0,140 |
| 21,00 Go | 0,183635 | 4,51 | 6,44 | 6,43 | 6,47 | 7,01 | 5,50 | 8,46 | 4,676 | 0,619 / 0,0144 / 0,122 |
| 22,99 Go | 0,133561 | 4,97 | 6,90 | 6,89 | 6,93 | 7,25 | 5,96 | 8,92 | 5,132 | 0,604 / 0,0127 / 0,116 |

Le coût « idéal » affiché par la passe (`ideal_bykind` dans `variant_R*.json`) est faux au-delà de ~8 bpw (connexions hyper des cœurs de
18 Go et plus) ; seuls les octets réels font foi.

La tête absorbe le reliquat du budget : son débit réel s'écarte donc un peu du nominal (celui de DeltaNet et de QSA), de 0 à +0,6 bit
selon la taille. À 6,3 Go, une première passe (R6p3, hors grille) avait poussé la tête à 1,32 bpw : à ce débit les experts coûtent plus
que l'estimation étalonnée à 11 Go. La ligne 6,30 Go ci-dessus est la passe refaite avec un plan recalé (R6p3b).

## 5. Reproduire

```bash
# prérequis : BF16 dans /workspace/models/qwen4-35b-a3b, venv (torch 2.11.0+cu128, transformers 5.26.0, tiktoken), GPU de 96 Go, 188 Go de RAM
cd /workspace/LUMEN_Q1_V3.1/formic_v2
python -B data/build_data_v2.py raw && python -B data/build_data_v2.py conv && python -B data/rebuild_traj_v2.py
python -B data/build_data_v2.py cal && python -B data/build_gen_contexts_cal_v2.py && python -B data/build_toolcalls_v2.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python -B lab/lab_server_v2.py &          # professeur, noyaux du Hub désactivés
lab/submit_v2.sh jobs/002_teacher_gen.py 3000 && python -B data/assemble_protocol_v2.py        # sessions du professeur, protocole P-Q
lab/submit_v2.sh jobs/009_teacher_gen_cal.py 3000 && python -B data/build_cal_agentic_v2.py final && python -B data/build_cal_B_v2.py
for j in 003_teacher_cache 005_fixed_blocks 007_T0; do lab/submit_v2.sh jobs/$j.py 3000; done  # caches, MTP et Vision, témoin (budget de référence)
python -B jobs/031_make_grid_jobs.py && lab/submit_v2.sh jobs/032_R11.py 6000                  # recette R à la taille de référence
for j in 033_R10 034_R14 038b_R15 036_R18 035_R21 038d_R23; do lab/submit_v2.sh jobs/$j.py 3000; done   # autres tailles (~25 min chacune)
lab/submit_v2.sh jobs/037_R6p3.py 3000 && lab/submit_v2.sh jobs/038e_R6p3b.py 3000              # 6,3 Go : seconde passe au plan recalé sur la première
python -B jobs/062_gel.py gel && python -B jobs/062_gel.py lire T0 R11                         # gel, puis lecture unique de la confirmation
python -B jobs/063_assemble_docs.py R6p3b R10 R11 R14 R15 R18 R21 R23                          # grille et rapport depuis results/
```

Les paquets ne sont pas dans le dépôt : un seul à la fois sur le disque du pod, supprimé après relecture ; leurs manifestes (taille
et SHA-256 de chaque fichier) sont dans `results/manifests/`.

## 6. Limites de la recette

* **Expérimentale.** Jugée sur la fidélité des logits et sur un contrôle de format ; aucune tâche d'agent exécutée de bout en bout.
* **Pas de moteur d'inférence.** Les vitesses de la grille sont estimées.
* **Qwen4 est sensible** : à ~2,2 bpw pour les experts, la KL globale reste à 0,30 et le top-1 par jeton à 78 %. La taille cible
  compte plus que tout autre levier (grille).
* **KL agentique tout jeton** : plancher de 0,55 dû au professeur lui-même ; les gains de la recette y sont réels mais mesurés
  au-dessus de ce fond. La règle de décision est restée celle enregistrée (KL agentique tout jeton d'abord).
* **Calibration** : composition choisie en deux essais (`cal_A`, `cal_B`), non optimisée au-delà ; une seule graine.
* **Experts peu routés** : 4,5 % des matrices `gate_up` restent sous le seuil et sont quantifiées au plus proche.
* **Contexte** : calibration à 2 048 jetons, évaluation jusqu'à 12 288 ; l'indexeur QSA (bit à bit) n'est pas exercé au-delà.
* **MTP et Vision** : recette fixe héritée de F1 / V1.5 ; MTP évalué par son taux d'acceptation, Vision sur 8 images synthétiques.
* **Disque du pod** : les paquets disparaissent avec le pod ; seuls les manifestes sont archivés.
