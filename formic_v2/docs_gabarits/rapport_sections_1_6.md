## 1. Méthode

* **Professeur.** `Qwen/Qwen4-35B-A3B` en BF16, révision `849378c8db0d4537b7c6731738147378729d8920` (33 fichiers safetensors, 113,65 Go).
  Graphe : `Qwen4MoeForConditionalGeneration` de Transformers 5.26.0, natif, experts en `grouped_mm`, attention `sdpa`, noyaux du Hub
  désactivés (`USE_HUB_KERNELS=NO`). Professeur et élèves passent dans **le même graphe**, avec les mêmes lots.
* **Mesure.** KL(professeur ‖ élève) exacte sur les 248 320 entrées du vocabulaire, en nats, par position ; accord top-1. Les états finaux
  du professeur (sortie du mélangeur final, 2048) sont mis en cache aux positions notées et rejoués avec sa tête d'origine. Position t
  notée = prédiction du jeton t+1 ; son segment est celui du jeton prédit.
* **Protocole P-Q.** Sélection (dev) : 150 fenêtres, 462 560 jetons. Confirmation (conf) : 154 fenêtres, 499 199 jetons, résultats
  scellés dans `/workspace/work_v2/sealed/` jusqu'au gel. Huit domaines : agentique, raisonnement, code, mathématiques, conversation,
  multilingue (16 fenêtres dont 4 en français), encyclopédique, long contexte (12 288 jetons, positions notées ≥ 8 192).
* **Agentique.** 66 fenêtres en dev (273 052 jetons), 70 en conf (315 336). Conversations existantes : ToolACE (10), glaive (6),
  trajectoires réelles d'agents de code OpenHands (6 en dev, 10 en conf) et SWE-smith (12), dont des sessions de 9 000 à 12 288 jetons.
  Sessions **écrites par le BF16** (32 par partie) : contextes ToolACE (8) et glaive (4), outils déclarés en grand nombre (4, une
  trentaine d'outils), agent de code sur un dépôt virtuel de vrais fichiers (10, outils simulés : lecture de fichiers, recherche,
  commandes), agent de recherche sur de vrais articles Wikipedia (6). Avec et sans pensée (efforts `off`, `low`, `high`).
* **Segments** d'après les segments du codeur officiel `encoding_qwen4.Qwen4ChatEncoder` : texte du modèle, raisonnement, appels
  d'outil, utilisateur, déclarations d'outils, réponses d'outil, système, jetons spéciaux (jetons de contrôle et noms de rôle).
  « Jetons écrits » = segments que le codeur marque `trainable` ; « jetons lus » = les autres. En dev : 44 483 écrits, 228 437 lus.
* **KL globale** = moyenne simple des KL des 8 domaines ; la moyenne par position sur tout le protocole est donnée à côté.
* **Intervalles.** Bootstrap apparié des fenêtres, 2 000 tirages, stratifié par domaine, IC à 95 % sur le rapport des KL − 1.
* **Règle de décision** (`results/criteres.json`, enregistrée avant toute variante, recopiée du mandat § 2 bis) : une variante n'est
  retenue que si elle baisse la KL agentique de la sélection au-delà de son IC **et** ne dégrade pas la KL globale au-delà du sien ;
  en cas d'égalité sur l'agentique, la KL globale départage. La KL agentique des jetons écrits est rapportée pour information.
* **Budget égal.** Cœur en VRAM = octets **réels** des fichiers FE8 des matrices E8 du texte + petits tenseurs bruts en BF16 + bloc
  MTP (429 335 423 octets). T0 : 11 018 563 229 octets. Variantes et recette : 11 026 3xx xxx octets (+0,071 % ; voir § 9).
  Table PLE (4 bits, pas global) et Vision (5 bpw) identiques pour tous, hors du cœur.
* **Disjonction.** Identifiants de source disjoints entre calibration, dev et conf (`results/protocol_pq.json`) ; trajectoires d'agents
  découpées par dépôt de code ; filtre de 13 mots de la calibration contre dev et conf, hors gabarit et échafaudage commun.
* **Comportement.** 246 tâches d'appel d'outil ToolACE hors calibration, génération gloutonne limitée à 384 jetons : part des tours
  terminés qui contiennent un appel bien formé, part où les fonctions appelées sont les fonctions attendues, part où les arguments
  sont aussi ceux attendus, part des tâches où les appels sont identiques à ceux du BF16.

## 2. Installation et professeur (C0) — mesuré

* Pod : RTX PRO 6000 Blackwell (97 887 Mio), PyTorch 2.11.0+cu128, 188 Go de RAM, 13,6 cœurs, 135 Go de disque libres au départ.
  `/workspace` est sur le disque du conteneur (`overlay`). Produit de matrices BF16 conforme (`results/c0_verif.json`).
* Architecture native dans Transformers 5.26.0. Les quatre fichiers `.py` du dépôt du modèle ont été lus ; seuls le tokeniseur et le
  gabarit (`tokenization_qwen4.py`, `encoding_qwen4.py`) sont exécutés, importés par leur chemin. Gabarit identique à l'exemple
  de `README-tokenizer.md`.
* Chargement : 15 s ; 70,97 Go sur le GPU, table PLE 40,96 Go en RAM. Forward : ~8 000 jetons/s. Génération gloutonne : ~20 jetons/s
  pour une séquence, ~225 jetons/s par lots de 24.
* Générations de contrôle conformes à la fiche : pensée (`<think>…</think>`), sans pensée, appel d'outil au balisage
  `<tool_call><function=…><parameter=…>` qui se parse, 8 images synthétiques lues correctement (formes, texte, histogramme,
  tableau, code, panneau en français ; `results/vision_check.json`).
* Inventaire : 56,82 Mds de poids ; cœur 35,90 Mds ; table PLE 20,48 Mds ; Vision 0,45 Md ; MTP **0,86 Md** (publié : ~2 Mds).
  Poids lus par jeton généré : 3,32 Mds, dont 30 % d'experts actifs (`results/inventaire_qwen4.json`).
* Deux incidents : téléchargement non prévu de noyaux compilés par le paquet `kernels` (~826 Mo, jamais chargés, désactivés ensuite) ;
  placement `device_map="auto"` inutilisable (table PLE envoyée sur le GPU), remplacé par un placement manuel.

## 3. Données — mesuré

| Jeu | Contenu | Jetons |
|---|---|---:|
| `cal_w` (témoin) | 640 documents × 2048 : 35 % conversations, outils et raisonnement au gabarit de Qwen4 (UltraChat, ToolACE, glaive-function-calling-v2, OpenThoughts-114k, glaive reasoning-v1-20m), 20 % code (Python, Rust, C/C++, JS), 15 % Wikipedia en, 15 % Wikipedia fr/de/es/ru/zh/ja/ar, 10 % MetaMathQA, 5 % FineWeb-Edu | 1 310 720 |
| `cal_A` | `cal_w` réduite au prorata (480 documents) + 59 documents de trajectoires réelles (OpenHands 15, SWE-smith 44) + 94 documents de sessions écrites par le BF16 (66 sessions, 83 074 jetons générés) | 1 296 384 |
| **`cal_B`** (retenue) | `cal_w` entière + les 153 documents agentiques de `cal_A` ; 178 855 jetons de réponses d'outil et 83 354 de déclarations d'outils dans les documents étiquetés | 1 624 064 |
| `cal_C` | `cal_B` + 160 documents SWE-smith de plus (54 sessions) | 1 951 744 |
| `cal_w2` | 1 280 documents de même composition que `cal_w` | 2 621 440 |
| P-Q dev / conf | voir § 1 ; 104 sessions écrites par le BF16 pour les deux parties (124 733 jetons générés, 24 tours tronqués à la longueur maximale) | 462 560 / 499 199 |
| Appels d'outil | 246 tâches ToolACE à un tour (lignes 1000–2399, hors calibration) | — |

Dépôts de code des trajectoires : OpenHands 3 en dev, 5 en conf, 3 en calibration ; SWE-smith 24, 38 et 62.

## 4. Plancher numérique — mesuré

* À lots identiques, le graphe est déterministe : professeur contre son propre cache, KL 0,00000, top-1 100 %.
* Entre exécutions équivalentes (fenêtres brutes évaluées une par une au lieu de par 8, mêmes poids) : KL 0,012 en moyenne, 0,028 au plus.
* **Agentique** (professeur contre lui-même, lot de 2 copies au lieu de 1, un tiers de la sélection) : KL **0,553** ; jetons écrits
  0,015 ; jetons lus 0,646 (réponses d'outil 0,694, déclarations d'outils 0,688, système 0,283, utilisateur 0,262).
* La même valeur apparaît dès qu'une perturbation dépasse l'arrondi BF16 : table PLE × (1 + 10⁻³ · bruit) 0,524 ; table PLE à 8 bits
  0,532 ; `embed` seul à ~6 bits 0,546. Une perturbation de la tête seule donne 0,0004 : le phénomène est dans la dynamique des états.
* Il dépend de la profondeur où entre la perturbation : experts des couches 0–9 seuls 0,93 sur les jetons lus, 30–39 seuls 0,16.

Conséquence : **la KL agentique tout jeton d'un modèle quantifié ne descend pas sous ~0,55** ; au-dessus, elle répond peu à la
taille de la perturbation. La KL des jetons que le modèle écrit n'a pas ce fond : le bruit numérique du professeur y vaut 0,015, et
elle répond normalement au débit (elle descend à 0,013 avec le cœur de 23 Go, § 9.1).
Détails : `ANALYSE_ARCHITECTURE_QWEN4.md` § 5.1, `results/diag_sensibilite_lue.json`.

## 5. Témoin T0 (F1 + V4 transposée) — mesuré

* Multiplicateurs : experts routés 0,943630 ; expert partagé, DeltaNet, QSA, `embed`, tête 0,471815. Connexions hyper, routeurs,
  indexeur, projections PLE et petits tenseurs bit à bit en BF16 (806 303 143 octets). Calibration `cal_w`.
* Passe : **515 s** ; pic 75,5 Gio ; 20 732 matrices E8 ; débits réels : experts 2,195 bpw, DeltaNet 3,092, QSA 3,081, expert partagé
  3,106, `embed` 3,149, tête 3,148 ; moyenne E8 2,2597 bpw (idéal 2,2610). Rapports bits LDLQ / au plus proche : 0,9998 à 1,0022.
* Couverture : 653 experts sur 10 240 (6,4 %) sous le seuil n_min pour `gate_up`, 132 (1,3 %) pour `down`.
* Cœur réel **11 018 563 229 octets** (+0,17 % des 11,0 Go visés). Paquet relu depuis ses fichiers : 20 732 matrices E8 et 639 petits
  tenseurs décodés, **0 différence** avec les poids évalués (72 s).
* Sélection : **KL agentique 1,081** [1,005 ; 1,151] (écrits 0,0718 ; lus 1,277 ; réponses d'outil 1,295) ; **KL globale 0,343**
  [0,325 ; 0,365] ; KL par jeton 0,790 ; top-1 76,6 % (code 92,0 %, math 91,1 %, agentique 72,9 %).
* Appels d'outil : se parsent 85,4 % (BF16 86,6 %), outil attendu 75,6 % (78,0 %), valides 56,5 % (56,9 %), identiques au BF16 61,0 %.

## 6. Où la KL se perd — mesuré (`results/diag_T0.json`)

| Modèle (agentique : une fenêtre sur deux ; autres : une sur trois) | KL agentique | écrits | lus | hors agentique |
|---|---:|---:|---:|---:|
| Élève T0 | 1,135 | 0,074 | 1,310 | 0,236 |
| T0, experts remis au professeur | 0,854 | 0,031 | 0,990 | 0,096 |
| T0, DeltaNet remis | 1,096 | 0,070 | 1,266 | 0,223 |
| T0, QSA remis | 1,118 | 0,072 | 1,291 | 0,230 |
| T0, expert partagé remis | 1,128 | 0,075 | 1,302 | 0,232 |
| T0, tête remise | 1,126 | 0,071 | 1,300 | 0,223 |
| T0, table PLE remise | 1,133 | 0,075 | 1,308 | 0,236 |
| Professeur + experts seuls (2,20 bpw) | 1,039 | 0,062 | 1,201 | 0,202 |
| Professeur + DeltaNet seul (3,09 bpw) | 0,758 | 0,022 | 0,880 | 0,066 |
| Professeur + QSA seul (3,08 bpw) | 0,674 | 0,017 | 0,783 | 0,050 |
| Professeur + tête seule (3,15 bpw) | 0,009 | 0,004 | 0,010 | 0,013 |
| Professeur + expert partagé / `embed` / table PLE seuls | 0,63–0,66 | 0,012–0,015 | 0,73–0,77 | 0,043–0,044 |
| Professeur + connexions hyper seules, au plus proche à 4,1 bpw | 0,817 | 0,022 | 0,949 | 0,075 |
| Professeur + indexeur QSA seul, au plus proche | 0,506 | 0,005 | 0,589 | 0,003 |

* Les **experts routés** portent l'essentiel : les remettre divise la KL hors agentique par 2,5 et celle des jetons écrits par 2,4.
* Par poids, DeltaNet, QSA et la tête sont 3,7 à 5,1 fois plus sensibles que les experts (texte brut, plancher retranché), les
  connexions hyper environ 20 fois (criblage sans LDLQ). Les excès isolés s'additionnent (0,190 pour 0,180).
* L'expert partagé, `embed` et la table PLE sont au plancher sur le texte brut et les jetons écrits.
* L'indexeur ne touche que les fenêtres de plus de 2 048 jetons, et presque pas les jetons écrits : il reste bit à bit (26 Mo).
