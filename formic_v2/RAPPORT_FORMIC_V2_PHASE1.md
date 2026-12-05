# Formic V2 — Phase 1 : recette LUMEN pour Qwen4-35B-A3B et grille taille → KL → vitesse

**4–5 décembre 2026 — pod RunPod, 1 × RTX PRO 6000 Blackwell 96 Go.** Mandat : `PROMPT_AGENT_FORMIC_V2_QWEN4.md`. Analyse :
`ANALYSE_ARCHITECTURE_QWEN4.md`. Plan : `PLAN_ADAPTATION_LUMEN_V2.md`. Recette : `RECETTE_LUMEN_FORMIC_V2.md`. Grille de décision :
`GRILLE_TAILLE_KL_VITESSE.md`. Journal : `results/decisions_log.md`. Format repris de `formic_inkling/RAPPORT_INKLING_F1.md`.

> Vocabulaire : **mesuré** (cette campagne, fichiers bruts dans `results/`), **publié** (par un tiers, non reproduit), **estimé**
> (calcul de ma part), **non testé**. KL et accord top-1 ne sont pas des pourcentages de capacités. Les tailles sont en Go décimaux
> (10⁹ octets) ; la mémoire des machines est en Gio.

## Réponse en une page

**Ce qui a été fait (mesuré).**

1. **Installation (C0).** Le BF16 officiel (révision `849378c8…`) se charge avec l'architecture native de Transformers 5.26.0, sans code
   distant pour le modèle. Gabarit, pensée, appels d'outil, images et MTP vérifiés. Inventaire : 56,82 Mds de poids, dont 35,90 Mds
   dans le cœur en VRAM (texte 35,04 + MTP 0,86), 20,48 Mds dans la table PLE et 0,45 Md pour la Vision ; 3,32 Mds lus par jeton.
2. **Analyse et plan (A, B).** Deux documents écrits avant toute variante coûteuse.
3. **Recette (C).** Témoin T0 = F1 + V4 transposée, à 11,02 Go de cœur ; 14 variantes à octets réels égaux ; recette **R** = les trois
   changements que la règle enregistrée retient ; gel ; confirmation scellée lue une fois.
4. **Grille (D).** Huit tailles de cœur, de 6,3 à 23 Go. Chacune est un vrai paquet, produit par une passe complète (aucune
   calibration réduite), relu depuis ses fichiers sans une différence, évalué sur la sélection et la confirmation et sur 246 appels
   d'outil. À part : la table PLE de 2 à 8 bits en fichiers réels, l'acceptation du MTP quantifié à quatre tailles, un contrôle
   Vision, et un modèle de mémoire et de vitesse par machine.

**La recette R** est celle de F1 / V1.5 (réseau E8 à codes doublés, un pas FP16 par ligne, LDLQ par blocs de 8 colonnes, Gram par
expert, codec FE8, aucun apprentissage, architecture inchangée) avec trois changements mesurés :

* les **connexions hyper** des quatre flux résiduels (nouvelles dans Qwen4, laissées en BF16 par le témoin : 37 % des octets lus par
  jeton) sont quantifiées en E8-LDLQ à +4 bits, et leurs octets rendus aux experts ;
* **DeltaNet, QSA, tête et expert partagé reçoivent +2 bits** par rapport aux experts routés (au lieu de +1) : leur sensibilité par
  poids, mesurée, est 3,7 à 5,1 fois celle des experts ;
* la **calibration** reçoit 153 documents de sessions d'agent (trajectoires réelles et sessions écrites par le BF16 avec des outils
  simulés), en plus du mélange de V1.5 rendu avec le gabarit de Qwen4.

La table PLE (20,48 Mds de poids, hors VRAM) est quantifiée avec un seul pas pour toute la table, à 4 bits (10,24 Go).

**À octets égaux (cœur 11,03 Go), sur la confirmation scellée :**

| | KL agentique [IC 95 %] | KL des jetons écrits | KL globale [IC 95 %] | Top-1 |
|---|---:|---:|---:|---:|
| Témoin T0 (F1 + V4 transposée) | 1,154 [1,090 ; 1,214] | 0,0784 | 0,350 [0,331 ; 0,370] | 75,9 % |
| **Recette R** | **1,018** [0,955 ; 1,078] | **0,0565** | **0,304** [0,287 ; 0,323] | 77,7 % |
| R contre T0 | **−11,8 %** [−12,7 ; −10,9] | **−28,0 %** [−32,7 ; −23,7] | **−13,1 %** [−13,9 ; −12,3] | |

**Un plancher à connaître (mesuré).** Le professeur comparé à lui-même, avec une simple différence de taille de lot, donne déjà une KL
agentique de **0,55** sur l'ensemble des jetons (0,015 sur les jetons que le modèle écrit, 0,65 sur ceux qu'il lit) : sur les longues
réponses d'outil et les déclarations d'outils, le graphe de référence amplifie le moindre arrondi. Aucune quantification ne descend
sous ce fond. La KL des jetons écrits et la KL globale, elles, répondent normalement au débit.

**La grille (sélection P-Q dev ; détail, confirmation et vitesses dans `GRILLE_TAILLE_KL_VITESSE.md`) :**

| Cœur en VRAM | Paquet complet (table PLE à 4 bits) | KL agentique [IC 95 %] | KL jetons écrits | KL globale [IC 95 %] | Top-1 | Appels valides (BF16 56,9 %) | Le cœur tient en entier sur (estimé, contexte de 32 k jetons sauf mention) |
|---|---:|---:|---:|---:|---:|---:|---|
| **6,30 Go** (non viable) | 16,82 Go | **1,890** [1,780 ; 1,992] | 0,2650 | 1,028 [0,971 ; 1,091] | 63,6 % | 10,6 % | cartes de 8 Gio, 12 Gio, 16 Gio, RTX 3090, MacBook Air M3 24 Gio |
| **10,00 Go** | 20,52 Go | **1,071** [0,993 ; 1,142] | 0,0663 | 0,361 [0,341 ; 0,385] | 76,6 % | 54,9 % | 12 Gio, 16 Gio, RTX 3090, MacBook Air M3 24 Gio |
| **11,03 Go** | 21,54 Go | **0,955** [0,882 ; 1,021] | 0,0536 | 0,296 [0,278 ; 0,317] | 78,5 % | 57,7 % | 12 Gio (≤ 23 k jetons), 16 Gio, RTX 3090, MacBook Air M3 24 Gio |
| **14,00 Go** | 24,52 Go | **0,774** [0,708 ; 0,834] | 0,0319 | 0,196 [0,184 ; 0,210] | 82,1 % | 59,8 % | 16 Gio, RTX 3090, MacBook Air M3 24 Gio |
| **15,00 Go** | 25,52 Go | **0,738** [0,673 ; 0,796] | 0,0260 | 0,177 [0,165 ; 0,190] | 82,9 % | 58,1 % | 16 Gio, RTX 3090, MacBook Air M3 24 Gio |
| **18,00 Go** | 28,52 Go | **0,660** [0,598 ; 0,713] | 0,0181 | 0,140 [0,130 ; 0,150] | 84,6 % | 56,1 % | RTX 3090 |
| **21,00 Go** | 31,52 Go | **0,619** [0,560 ; 0,671] | 0,0144 | 0,122 [0,113 ; 0,132] | 85,5 % | 59,3 % | RTX 3090 |
| **22,99 Go** | 33,51 Go | **0,604** [0,545 ; 0,656] | 0,0127 | 0,116 [0,107 ; 0,126] | 85,8 % | 58,9 % | RTX 3090 |

**Trois constats.**

* **À partir de 21 Go de cœur, le modèle quantifié est au niveau du bruit numérique du professeur** sur ce que le modèle écrit (KL
  0,0144 à 21 Go, 0,0127 à 23 Go, pour 0,015 quand le BF16 est comparé à lui-même) ; la KL agentique tout jeton (0,619, puis
  0,604) approche le fond de 0,55.
* **Entre 10 et 15 Go, chaque Go compte ; sous 10 Go, le modèle se défait.** De 10 à 15 Go, la KL des jetons écrits est divisée par
  2,5 et la KL globale par 2,0. À 6,3 Go : KL globale 1,028, top-1 63,6 %, 10,6 % d'appels d'outil valides. Qwen4
  n'active que 3,3 Mds de poids par jeton : il supporte mal les bas débits.
* **La vitesse (estimée) dépend peu de la taille** tant que le cœur tient en VRAM : étalonné sur V1 et V1.5, le modèle dit que Qwen4
  est limité par le nombre de matrices appliquées par jeton (~1 280), pas par les octets lus. Sur chaque machine, le bon choix est donc
  le plus gros cœur qui tient. Sans spéculation MTP, Formic V2 serait un peu plus lent que V1.5 ; avec elle (82 à 86 % des jetons
  proposés acceptés, mesuré) il passe devant ; regrouper les experts dans le runtime donnerait un vrai écart.

**Tailles recommandées** (la décision revient à l'opérateur) :

1. **21 Go de cœur pour la RTX 3090 24 Go** : jetons écrits au niveau du bruit du professeur (0,0144), KL globale 0,122 ; 2,7 Go de marge avec
   32 k jetons de contexte ; ~56 jetons/s estimés, ~70 avec MTP. Le cœur de 23 Go tient aussi (marge 0,7 Go) pour
   un gain de −5 % sur la KL globale.
2. **15 Go pour le MacBook Air M3 24 Go et les cartes de 16 Go** : KL agentique 0,738, jetons écrits 0,0260, KL globale
   0,177 ; table PLE sur SSD sur le Mac ; ~14 → ~18 jetons/s estimés sur le M3. Repli à 14 Go (0,0319 / 0,196) si la
   mémoire réelle du runtime dépasse l'estimation (marge de 0,1 Go sur une carte de 16 Go, 0,6 Go sur le M3, à 32 k jetons).
3. **11 Go pour les cartes de 12 Go** : KL agentique 0,955, jetons écrits 0,0536, KL globale 0,296 ; tient jusqu'à
   ~23 k jetons de contexte ; ~51 → ~64 jetons/s estimés sur une RTX 3060. Repli à 10 Go (0,0663 / 0,361) pour 32 k jetons.
4. **Cartes de 8 Go** : aucun paquet fidèle ne tient en entier. Piste non testée : le cœur de 10 Go en mode hybride, experts peu
   sollicités en RAM (~42 jetons/s estimés sur une RTX 3060 Ti, fourchette 28 à 47).

Les tailles exactes peuvent être ajustées au dixième de Go une fois la mémoire du runtime mesurée : un paquet se refait en ~25 min
de GPU avec ce code.

**Ce qui n'a pas été fait.** Aucun runtime, donc aucune vitesse mesurée. Aucune tâche d'agent de bout en bout. Aucun GGUF concurrent
mesuré (accord requis). Contexte limité à 12 288 jetons à l'évaluation. Aucun apprentissage (interdit ; pistes décrites dans le plan).

**Budget.** 10,3 h de pod à la clôture de ce rapport, soit ~28,1 $ sur 40 $ ; ~11,9 $ restants.

---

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

## 7. Variantes de la phase C et sélection — mesuré

Toutes au même budget de cœur (11,026 Go ; T0 : 11,019 Go), table PLE à 4 bits, sélection P-Q dev. Rapport des KL − 1 et IC à 95 %
apparié par fenêtre (`results/compare_*_dev.json`). Une variante coûte une passe de 8,6 à 13,5 min, plus ~5 min d'évaluations.

| Variante | Changement par rapport à T0 | Contre | KL agentique | Jetons écrits | KL globale | Règle enregistrée |
|---|---|---|---:|---:|---:|---|
| V1-hc | connexions hyper en E8-LDLQ à 3,2 bpw (au lieu de BF16), octets rendus à toutes les familles | T0 | −1,1 % [−2,1 ; −0,1] | −6,4 % [−11,0 ; −0,8] | −6,8 % [−7,7 ; −6,0] | retenue, puis dépassée |
| **V1b-hc6** | connexions hyper à 6,2 bpw | T0 | −3,3 % [−4,2 ; −2,6] | −8,7 % [−12,5 ; −4,2] | −7,1 % [−8,0 ; −6,1] | **retenue** |
| | | V1 | −2,3 % [−3,3 ; −1,2] | −2,5 % [−7,3 ; +2,4] | −0,3 % [−1,2 ; +0,7] | préférée à V1 |
| V2-cal | calibration `cal_A` | T0 | −4,6 % [−5,5 ; −3,6] | −7,0 % [−12,0 ; −1,8] | −1,6 % [−2,4 ; −0,7] | retenue, puis dépassée |
| **V2b-calB** | calibration `cal_B` (`cal_w` entière + 153 documents agentiques) | T0 | −4,7 % [−5,6 ; −3,9] | −11,3 % [−16,4 ; −6,0] | −2,7 % [−3,5 ; −1,9] | **retenue** |
| | | V2 | −0,2 % [−1,1 ; +0,7] | −4,6 % [−8,8 ; +0,1] | −1,1 % [−1,9 ; −0,4] | égalité agentique, la KL globale départage |
| V2c-calC | `cal_B` + 160 documents SWE-smith | V2b | −0,3 % [−1,0 ; +0,5] | +1,1 % [−3,7 ; +6,5] | +0,3 % [−0,5 ; +1,2] | égale : non retenue |
| **V3a-fam** | DeltaNet, QSA, tête, expert partagé à +2 bits (4,0 à 4,1 bpw) | T0 | −3,2 % [−4,0 ; −2,4] | −5,1 % [−10,3 ; −0,1] | −4,1 % [−4,9 ; −3,2] | **retenue** |
| V3d-fam3 | les mêmes à +3 bits | V3a | +1,6 % [+0,5 ; +2,6] | +3,0 % [−1,8 ; +8,8] | +1,5 % [+0,5 ; +2,5] | écartée |
| V3b-tôt | experts : couches 0–9 à +0,4 bit, 10–19 à +0,1, 20–39 à −0,25 | T0 | +1,3 % [+0,6 ; +2,2] | +9,2 % [+3,5 ; +14,7] | +7,6 % [+6,3 ; +8,8] | écartée |
| V3c-tard | experts : couches 0–9 à −0,4 bit, 10–19 à −0,1, 20–39 à +0,25 | T0 | +1,6 % [+0,7 ; +2,4] | −5,2 % [−10,9 ; +0,2] | −1,4 % [−2,6 ; −0,3] | non retenue |
| V4-spec | 280 lignes de jetons de contrôle et de rôle de `embed` et de la tête au pas ÷ 4 | T0 | +0,5 % [−0,1 ; +1,1] | −3,3 % [−8,0 ; +2,4] | −1,0 % [−1,8 ; −0,3] | non retenue |
| V5a | Gram : jetons écrits × 3 dans les documents étiquetés de `cal_B` (22 923 jetons, 1,4 %) | V2b | +0,4 % [−0,4 ; +1,2] | −1,2 % [−5,3 ; +2,9] | +0,3 % [−0,4 ; +1,0] | non retenue |
| V5b | Gram : réponses d'outil × 3 (178 855 jetons, 11 %) | V2b | −0,6 % [−1,3 ; +0,1] | −0,4 % [−5,2 ; +4,2] | +0,2 % [−0,7 ; +1,0] | non retenue (IC touche 0) |
| V7 | Gram des experts pondéré par (poids de routage)² | V2b | −0,2 % [−0,8 ; +0,5] | −2,0 % [−6,5 ; +2,7] | −0,0 % [−0,8 ; +0,8] | non retenue |
| V8 | `embed` à ~6 bpw | T0 | +2,0 % [+1,1 ; +2,9] | +1,5 % [−3,2 ; +7,0] | +3,3 % [+2,5 ; +4,1] | écartée |

Lecture :
* **Trois leviers marchent et s'additionnent** : quantifier les connexions hyper à un débit élevé (les octets libérés vont aux
  experts), donner +2 bits aux familles denses lues à chaque jeton, et enrichir la calibration en sessions d'agent.
* **L'allocation par sensibilité mesurée a tenu** : le modèle (excès de KL isolé par poids, loi en 4^(−débit)) prédisait +0,9 à
  +1,2 bit de plus pour DeltaNet, QSA et la tête, soit −8 % d'excès sur le texte brut ; V3a mesure −6 %, et V3d confirme que +3
  bits est trop. C'est la première allocation non uniforme qui gagne depuis V4 ; les deux essais de V7 reposaient sur des modèles
  non prédictifs.
* **La profondeur ne se penche dans aucun sens** sous la règle enregistrée. V3c est le seul cas où le critère des jetons écrits
  aurait choisi autrement (jetons écrits −5,2 %, KL globale −1,4 %, mais KL agentique tout jeton +1,6 %).
* **La calibration compte pour l'agentique** : 153 documents de sessions d'agent (9 % de la calibration) donnent −4,7 % sur la KL
  agentique et −11,3 % sur les jetons écrits. Doubler les trajectoires réelles (V2c) n'ajoute rien.
* **Les pondérations du Gram n'apportent rien de mesurable** (V5a, V5b, V7). V5a ne pondère que 1,4 % des jetons : les documents de
  conversation de `cal_w` ne sont pas étiquetés par segment ; ce levier reste donc **peu testé**.
* Les variantes mesurées avant 23:50 UTC avaient 7,9 Mo de plus que T0 dans la tête (0,071 % du cœur) : avantage estimé contre T0
  de −0,6 % sur la KL globale et −0,14 % sur la KL agentique, sans effet sur les décisions (V4 exceptée, qui n'est pas retenue).

## 8. Recette R, gel et confirmation — mesuré

* **R = V1b + V3a + V2b** : experts à m, DeltaNet / QSA / tête / expert partagé à m / 4, `embed` à m / 2, connexions hyper à m / 16,
  calibration `cal_B`. À 11,026 Go : m = 0,915445 ; débits réels experts 2,236 bpw, DeltaNet 4,124, QSA 4,112, expert partagé
  4,141, tête 4,401, `embed` 3,192, connexions hyper 6,122 ; petits tenseurs bruts 126,8 Mo.
* R contre chaque variante retenue seule (sélection) : contre V1b −8,6 % [−9,4 ; −7,7] sur la KL agentique et −7,1 % sur la
  globale ; contre V3a −8,7 % et −10,1 % ; contre V2b −7,2 % et −11,4 %. R est retenue.
* **Gel** : `results/selection.lock.json`, 5 décembre 02:30:05 UTC, finalistes T0 et R11, avec les empreintes SHA-256 des 32 fichiers
  scellés. Aucun résultat de confirmation n'avait été lu avant.
* **Confirmation** (154 fenêtres, lue une fois, `results/confirmation_T0_R11.json`) :

| | KL agentique [IC 95 %] | Jetons écrits | Jetons lus | Réponses d'outil | KL globale [IC 95 %] | KL par jeton | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Témoin T0 | 1,154 [1,090 ; 1,214] | 0,0784 | 1,310 | 1,301 | 0,350 [0,331 ; 0,370] | 0,874 | 75,9 % |
| **Recette R** | **1,018** [0,955 ; 1,078] | **0,0565** | 1,158 | 1,173 | **0,304** [0,287 ; 0,323] | 0,769 | 77,7 % |
| R contre T0 | **−11,8 %** [−12,7 ; −10,9] | **−28,0 %** [−32,7 ; −23,7] | — | −9,8 % [−10,9 ; −8,9] | **−13,1 %** [−13,9 ; −12,3] | −12,0 % | |

  Par domaine en confirmation (T0 → R) : raisonnement 0,379 → 0,332 ; code 0,135 → 0,119 ; math 0,115 → 0,101 ; conversation
  0,286 → 0,250 ; multilingue 0,324 → 0,275 ; encyclopédique 0,212 → 0,183 ; long contexte 0,192 → 0,153. La confirmation reproduit
  la sélection (−11,6 % / −25,3 % / −13,7 %).
* **Paquet** de R à 11,026 Go : 20 894 matrices E8 et 477 petits tenseurs relus, 0 différence avec les poids évalués. Supprimé ensuite
  (un seul paquet à la fois sur le disque) ; manifeste : `results/manifests/manifest_R11.json`.
* **Appels d'outil** (246 tâches) : R se parse à 85,8 % (BF16 86,6 %), outil attendu 75,2 % (78,0 %), valides 57,7 % (56,9 %),
  identiques au BF16 59,3 %. La KL ne cache pas de régression de format.

## 9. Phase D : taille, table PLE, MTP, Vision, machines

### 9.1 Courbe KL / taille — mesuré

Recette R inchangée à chaque taille : mêmes rapports de multiplicateurs, `m` calé sur le budget de cœur, la tête absorbe le reliquat
(écart au budget ≤ 0,032 %). Même calibration `cal_B` complète pour tous les points. Une taille coûte ~24 min : passe (13 min),
sélection et confirmation (4 min), relecture du paquet (1 min), 246 appels d'outil (5 min). Chaque paquet a été relu depuis ses
fichiers FE8 : 20 894 matrices E8 et 477 petits tenseurs, **0 différence** avec les poids évalués, à toutes les tailles ; puis
supprimé (manifestes dans `results/manifests/manifest_R*.json`).

| Cœur (réel) | Experts / denses / hc (bpw réels) | KL agentique dev [IC 95 %] | écrits dev | lus dev | KL globale dev [IC 95 %] | KL par jeton dev | top-1 dev | KL agentique conf [IC 95 %] | écrits conf | réponses d'outil conf | KL globale conf [IC 95 %] | top-1 conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **6,30 Go** (R6p3b) (non viable) | 1,17 / 2,88 / 4,87 | 1,890 [1,780 ; 1,992] | 0,2650 | 2,206 | 1,028 [0,971 ; 1,091] | 1,559 | 63,6 % | 1,979 [1,907 ; 2,051] | 0,2850 | 2,112 | 1,034 [0,976 ; 1,098] | 63,2 % |
| **10,00 Go** (R10) | 2,00 / 3,91 / 5,87 | 1,071 [0,993 ; 1,142] | 0,0663 | 1,267 | 0,361 [0,341 ; 0,385] | 0,792 | 76,6 % | 1,130 [1,064 ; 1,191] | 0,0753 | 1,286 | 0,368 [0,347 ; 0,391] | 76,0 % |
| **11,03 Go** (R11) | 2,24 / 4,20 / 6,12 | 0,955 [0,882 ; 1,021] | 0,0536 | 1,131 | 0,296 [0,278 ; 0,317] | 0,696 | 78,5 % | 1,018 [0,955 ; 1,078] | 0,0565 | 1,173 | 0,304 [0,287 ; 0,323] | 77,7 % |
| **14,00 Go** (R14) | 2,91 / 4,97 / 6,83 | 0,774 [0,708 ; 0,834] | 0,0319 | 0,919 | 0,196 [0,184 ; 0,210] | 0,546 | 82,1 % | 0,825 [0,768 ; 0,879] | 0,0341 | 0,962 | 0,202 [0,190 ; 0,215] | 81,3 % |
| **15,00 Go** (R15) | 3,14 / 5,20 / 7,06 | 0,738 [0,673 ; 0,796] | 0,0260 | 0,877 | 0,177 [0,165 ; 0,190] | 0,516 | 82,9 % | 0,786 [0,729 ; 0,840] | 0,0284 | 0,918 | 0,183 [0,172 ; 0,194] | 82,1 % |
| **18,00 Go** (R18) | 3,82 / 5,92 / 7,76 | 0,660 [0,598 ; 0,713] | 0,0181 | 0,785 | 0,140 [0,130 ; 0,150] | 0,454 | 84,6 % | 0,696 [0,641 ; 0,748] | 0,0185 | 0,817 | 0,144 [0,135 ; 0,154] | 83,9 % |
| **21,00 Go** (R21) | 4,51 / 6,59 / 8,46 | 0,619 [0,560 ; 0,671] | 0,0144 | 0,737 | 0,122 [0,113 ; 0,132] | 0,422 | 85,5 % | 0,654 [0,601 ; 0,706] | 0,0155 | 0,768 | 0,129 [0,120 ; 0,139] | 84,8 % |
| **22,99 Go** (R23) | 4,97 / 6,99 / 8,92 | 0,604 [0,545 ; 0,656] | 0,0127 | 0,720 | 0,116 [0,107 ; 0,126] | 0,411 | 85,8 % | 0,637 [0,584 ; 0,687] | 0,0143 | 0,751 | 0,123 [0,114 ; 0,132] | 85,2 % |

La confirmation des tailles de la grille a été lue une fois, à la fin (`results/confirmation_R11_*.json`) : ces tailles appliquent la
recette gelée et ne sont pas des candidats à une sélection. KL globale de la confirmation rapportée à celle de la sélection, de la
plus petite taille à la plus grande : +0,6 %, +1,8 %, +2,6 %, +2,8 %, +3,3 %, +3,2 %, +5,2 %, +5,7 % ; KL agentique : +4,7 %, +5,4 %,
+6,6 %, +6,5 %, +6,5 %, +5,4 %, +5,7 %, +5,4 %. Les deux moitiés donnent le même classement et la même pente.

Par domaine (KL, sélection) :

| Cœur | agentique | raisonnement | code | math | conversation | multilingue | encyclopédique | long contexte | top-1 par jeton |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,30 Go (non viable) | 1,890 | 1,064 | 0,638 | 0,535 | 0,839 | 1,460 | 0,786 | 1,009 | 63,6 % |
| 10,00 Go | 1,071 | 0,396 | 0,190 | 0,139 | 0,273 | 0,349 | 0,212 | 0,258 | 76,6 % |
| 11,03 Go | 0,955 | 0,337 | 0,142 | 0,099 | 0,216 | 0,264 | 0,164 | 0,193 | 78,5 % |
| 14,00 Go | 0,774 | 0,244 | 0,075 | 0,058 | 0,121 | 0,125 | 0,080 | 0,095 | 82,1 % |
| 15,00 Go | 0,738 | 0,217 | 0,060 | 0,048 | 0,105 | 0,102 | 0,066 | 0,078 | 82,9 % |
| 18,00 Go | 0,660 | 0,175 | 0,036 | 0,030 | 0,074 | 0,059 | 0,038 | 0,046 | 84,6 % |
| 21,00 Go | 0,619 | 0,157 | 0,023 | 0,023 | 0,057 | 0,040 | 0,027 | 0,032 | 85,5 % |
| 22,99 Go | 0,604 | 0,150 | 0,021 | 0,020 | 0,050 | 0,035 | 0,023 | 0,028 | 85,8 % |

Agentique par segment (KL, sélection) :

| Cœur | texte du modèle | raisonnement | appels d'outil | utilisateur | déclarations d'outils | réponses d'outil | système | spéciaux | **écrits** | **lus** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,30 Go (non viable) | 0,318 | 0,458 | 0,1269 | 1,924 | 2,589 | 2,115 | 2,602 | 1,820 | 0,2650 | 2,206 |
| 10,00 Go | 0,0897 | 0,1215 | 0,0193 | 0,930 | 1,335 | 1,300 | 1,067 | 0,774 | 0,0663 | 1,267 |
| 11,03 Go | 0,0693 | 0,0967 | 0,0193 | 0,803 | 1,174 | 1,170 | 0,849 | 0,693 | 0,0536 | 1,131 |
| 14,00 Go | 0,0407 | 0,0558 | 0,0106 | 0,594 | 0,947 | 0,966 | 0,542 | 0,470 | 0,0319 | 0,919 |
| 15,00 Go | 0,0346 | 0,0432 | 0,0079 | 0,558 | 0,896 | 0,927 | 0,514 | 0,416 | 0,0260 | 0,877 |
| 18,00 Go | 0,0239 | 0,0289 | 0,0053 | 0,463 | 0,807 | 0,835 | 0,406 | 0,307 | 0,0181 | 0,785 |
| 21,00 Go | 0,0183 | 0,0246 | 0,0055 | 0,433 | 0,760 | 0,784 | 0,379 | 0,251 | 0,0144 | 0,737 |
| 22,99 Go | 0,0164 | 0,0235 | 0,0042 | 0,405 | 0,751 | 0,765 | 0,381 | 0,246 | 0,0127 | 0,720 |

Appels d'outil (246 tâches à un tour, glouton) :

| Modèle | Appel bien formé | Fonctions attendues | Arguments attendus (« valides ») | Mêmes appels que le BF16 |
|---|---:|---:|---:|---:|
| BF16 (professeur) | 86,6 % | 78,0 % | 56,9 % | — |
| 6,30 Go (non viable) | 24,4 % | 17,1 % | 10,6 % | 16,7 % |
| 10,00 Go | 82,9 % | 74,4 % | 54,9 % | 60,2 % |
| 11,03 Go | 85,8 % | 75,2 % | 57,7 % | 59,3 % |
| 14,00 Go | 88,6 % | 76,0 % | 59,8 % | 63,8 % |
| 15,00 Go | 88,2 % | 78,0 % | 58,1 % | 66,3 % |
| 18,00 Go | 86,2 % | 76,8 % | 56,1 % | 69,5 % |
| 21,00 Go | 88,6 % | 79,3 % | 59,3 % | 69,5 % |
| 22,99 Go | 86,6 % | 77,6 % | 58,9 % | 70,7 % |

Lecture :

* **Sous 10 Go, le modèle se défait.** À 6,3 Go (experts à ~1,2 bpw) : KL globale 1,028, top-1 63,6 %, 24,4 % d'appels
  d'outil qui se parsent encore (10,6 % de valides). Le paquet n'est pas utilisable comme agent.
* **De 10 à 15 Go, la pente est forte.** KL des jetons écrits 0,0663 → 0,0260 (÷ 2,5) ; KL globale 0,361 → 0,177
  (÷ 2,0). Un Go de plus vaut −18 % de KL globale entre 10 et 11 Go, encore −10 % entre 14 et 15 Go.
* **De 15 à 21 Go, le gain continue en ralentissant** : KL globale 0,177 → 0,140 → 0,122 ; les jetons écrits passent sous
  le bruit numérique du professeur (0,015) à 21 Go (0,0144).
* **Au-delà** : à 23 Go, 0,0127 sur les jetons écrits et 0,116 de KL globale, soit −5 % pour 2 Go de plus.
* **La KL agentique tout jeton** descend de 1,071 (10 Go) à 0,604 (23 Go) et bute sur le fond du professeur (0,55). Elle est
  portée par les jetons lus : réponses d'outil 1,300 → 0,765.
* **Le format des appels d'outil tient dès 10 Go** : 54,9 à 59,8 % d'appels « valides » selon la taille pour 56,9 % au BF16 (les écarts
  de 2 à 3 points sont dans le bruit de 246 tâches) ; la part des appels identiques à ceux du BF16 monte de 60,2 % (10 Go) à
  70,7 % (23 Go).
* Tous les domaines suivent la même pente ; multilingue et conversation gagnent le plus entre 11 et 14 Go (0,264 → 0,125 ;
  0,216 → 0,121).

### 9.2 Table PLE — mesuré

Cœur de 11,03 Go fixé ; chaque débit écrit en 128 fichiers FE8 réels ; trois fragments relus et comparés aux lignes évaluées.

| Débit de la table PLE | Octets réels | KL agentique | Jetons écrits | Jetons lus | KL globale | Code | Relecture de 3 fragments |
|---|---:|---:|---:|---:|---:|---:|---|
| 2 bits (2,00 bpw réels) | 5,12 Go | 0,997 | 0,0553 | 1,181 | 0,315 | 0,190 | 0 différence |
| 3 bits (3,00 bpw réels) | 7,68 Go | 0,963 | 0,0543 | 1,139 | 0,299 | 0,149 | 0 différence |
| 4 bits (4,00 bpw réels) | 10,24 Go | 0,955 | 0,0536 | 1,131 | 0,296 | 0,142 | 0 différence |
| 6 bits (6,00 bpw réels) | 15,36 Go | 0,950 | 0,0544 | 1,124 | 0,295 | 0,140 | 0 différence |
| 8 bits (7,46 bpw réels) | 19,09 Go | 0,948 | 0,0527 | 1,123 | 0,296 | 0,139 | 0 différence |
| BF16 (table du professeur) | 40,96 Go | 0,953 | 0,0543 | 1,128 | 0,295 | 0,139 | — |

* À partir de 4 bits, la table quantifiée vaut la table BF16 : les écarts entre 4, 6, 8 et 16 bits sont dans le bruit.
* 3 bits (7,68 Go) : +0,8 % de KL agentique, +1,0 % de KL globale, code +5 %. 2 bits (5,12 Go) : +4,4 %, +6,4 %, code +34 %.
* La règle « un pas pour toute la table » tient parce que toutes les lignes utiles ont la même norme (`results/ple_regle_criblage.json`).
* La table ne compte ni dans la VRAM ni dans la vitesse : 16 lignes de 128 poids lues par jeton.

### 9.3 MTP — mesuré (taux d'acceptation, pas une vitesse)

`generate(use_mtp=True)` de Transformers, 40 invites (16 appels d'outil, 12 conversations, 12 raisonnements), 96 jetons gloutons. Le MTP
propose un jeton par passe ; le modèle principal le vérifie. MTP quantifié = bloc fixe du paquet (E8 au plus proche, 429 Mo).

| Modèle principal | MTP | Jetons par passe | Acceptation | Appels d'outil | Conversation | Raisonnement |
|---|---|---:|---:|---:|---:|---:|
| BF16 | BF16 | 1,871 | 87,1 % | 95,5 % | 76,7 % | 85,5 % |
| BF16 | E8 à 4,00 bpw | 1,869 | 86,9 % | 95,0 % | 75,0 % | 86,4 % |
| BF16 | E8 à 3,01 bpw | 1,837 | 83,7 % | 93,8 % | 73,7 % | 80,0 % |
| BF16 | E8 à 2,52 bpw | 1,842 | 84,2 % | 94,5 % | 71,1 % | 82,6 % |
| **Recette R, cœur 6,30 Go** | E8 à 4,00 bpw | 1,687 | 68,7 % | 71,6 % | 62,6 % | 68,9 % |
| Recette R, cœur 6,30 Go, première passe hors grille (tête à 1,32 bpw) | E8 à 4,00 bpw | 1,565 | 56,5 % | 53,7 % | 53,3 % | 62,5 % |
| **Recette R, cœur 11,03 Go** | E8 à 4,00 bpw | 1,824 | 82,4 % | 91,3 % | 69,9 % | 82,0 % |
| **Recette R, cœur 15,00 Go** | E8 à 4,00 bpw | 1,842 | 84,2 % | 91,1 % | 74,3 % | 83,4 % |
| **Recette R, cœur 18,00 Go** | E8 à 4,00 bpw | 1,859 | 85,9 % | 94,7 % | 73,6 % | 84,9 % |

* Le MTP supporte la quantification : 86,9 % à 4 bpw contre 87,1 % en BF16 ; 83,7 % à 3 bpw.
* L'acceptation suit la fidélité de l'élève : 68,7 % à 6,3 Go, 82,4 % à 11,03 Go, 84,2 % à 15 Go, 85,9 % à 18 Go, pour 86,9 %
  avec le professeur. Pour les autres tailles, le modèle de vitesse interpole.
* Bloc MTP mesuré : 0,859 Md de poids (publié : ~2 Mds).

### 9.4 Vision — mesuré, contrôle seulement

8 images synthétiques (formes, texte, histogramme, tableau, code, panneau), prétraitement écrit à la main. Tour Vision à 5 bpw
(279 Mo) avec le texte du professeur : KL 0,038, top-1 96,4 %. Élève de 11,03 Go : KL 0,281 avec la tour BF16, 0,289 avec la tour à
5 bpw ; top-1 89,2 %. La tour quantifiée ne coûte presque rien ; ce n'est pas une évaluation de la Vision.
(`results/vision_check.json`, `results/vision_R11.json`)

### 9.5 Mémoire par machine — estimé

Mémoire hors poids (`jobs/050_vitesse.py`) : 0,8 Go d'exécution (hypothèse) ; état récurrent des 30 couches DeltaNet : 63 Mo,
indépendant du contexte ; cache clé-valeur des 10 couches QSA et clés de l'indexeur : 21,1 Ko par jeton de contexte (0,09 Go à 4 k
jetons, 0,69 Go à 32 k) ; 0,5 Go pour l'affichage sur une carte de bureau (hypothèse) ; Mac : 2/3 de la mémoire unifiée utilisables
par le GPU (limite par défaut de Metal sur ces machines, publié, non vérifié).

| Machine | Mémoire | Utilisable pour le modèle | Cœur maximal à 4 k jetons | Cœur maximal à 32 k jetons | Plus gros cœur mesuré qui tient à 32 k | à 4 k |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060 Ti 8 Go | 8 Gio = 8,59 Go | 8,09 Go | 7,14 Go | 6,53 Go | 6,30 Go (non viable) | 6,30 Go (non viable) |
| RTX 3060 12 Go | 12 Gio = 12,88 Go | 12,38 Go | 11,44 Go | 10,83 Go | 10,00 Go | 11,03 Go |
| RTX 4070 12 Go | 12 Gio = 12,88 Go | 12,38 Go | 11,44 Go | 10,83 Go | 10,00 Go | 11,03 Go |
| RTX 5070 12 Go | 12 Gio = 12,88 Go | 12,38 Go | 11,44 Go | 10,83 Go | 10,00 Go | 11,03 Go |
| RTX 4060 Ti 16 Go | 16 Gio = 17,18 Go | 16,68 Go | 15,73 Go | 15,12 Go | 15,00 Go | 15,00 Go |
| RTX 5060 Ti 16 Go | 16 Gio = 17,18 Go | 16,68 Go | 15,73 Go | 15,12 Go | 15,00 Go | 15,00 Go |
| RTX 3090 24 Go | 24 Gio = 25,77 Go | 25,27 Go | 24,32 Go | 23,71 Go | 22,99 Go | 22,99 Go |
| MacBook Air M3 24 Go | 24 Gio = 25,77 Go | 17,18 Go | 16,23 Go | 15,62 Go | 15,00 Go | 15,00 Go |
| MacBook M4 16 Go | 16 Gio = 17,18 Go | 11,45 Go | 10,50 Go | 9,90 Go | 6,30 Go (non viable) | 10,00 Go |

**Correction faite en cours de campagne** (5 décembre, 04:20 UTC) : la première version du modèle comptait la mémoire des cartes en Go
décimaux ; elle est en Gio. Les seuils annoncés à l'opérateur avant cette heure (10,55 / 14,55 / 21,95 Go) étaient trop prudents de
0,6 à 1,8 Go. Les points à 15 et 23 Go ont été ajoutés à la grille pour cette raison.

Si le cœur ne tient pas en entier, les experts qui débordent en RAM sont lus par le PCIe. Le mandat cite V1.5 en hybride sur une
RTX 2050 (~6 jetons/s, chiffre de l'opérateur) : plus de la moitié du modèle y était hors d'une carte de portable. Pour un cœur qui
dépasse la VRAM de 20 à 40 %, une estimation (**non testée**) est moins sévère. Hypothèses : matrices lues en entier en VRAM, `embed`
en RAM, experts les plus sollicités en VRAM, les autres envoyés à la demande ; part des activations hors VRAM **mesurée** sur la
calibration (`results/pass_R*.json` : la moitié la plus sollicitée des experts reçoit ~75 % des activations) ; lien à 3 / 8 / 16 Go/s
et 60 / 30 / 15 µs par transfert (hypothèses non étalonnées).

| Machine | Cœur | KL écrits / globale (mesuré) | Experts en VRAM | Activations hors VRAM (mesuré sur la calibration) | Lectures par le PCIe par jeton | Vitesse estimée sans MTP [pessimiste ; optimiste] | Pour comparer : plus gros cœur mesuré qui tient en entier |
|---|---|---|---|---|---|---|---|
| RTX 3060 Ti 8 Go | 10,00 Go | 0,0663 / 0,361 | 67 % | 12,7 % | 41 (32 Mo) | ~42 [28 ; 47] | 6,30 Go (non viable) : 0,2650 / 1,028 ; ~56 j/s |
| RTX 3060 Ti 8 Go | 11,03 Go | 0,0536 / 0,296 | 59 % | 18,3 % | 59 (51 Mo) | ~37 [23 ; 44] | 6,30 Go (non viable) : 0,2650 / 1,028 ; ~56 j/s |
| RTX 3060 12 Go | 14,00 Go | 0,0319 / 0,196 | 80 % | 5,3 % | 17 (20 Mo) | ~42 [31 ; 45] | 11,03 Go : 0,0536 / 0,296 ; ~51 j/s |
| RTX 3060 12 Go | 15,00 Go | 0,0260 / 0,177 | 74 % | 8,6 % | 27 (34 Mo) | ~39 [26 ; 43] | 11,03 Go : 0,0536 / 0,296 ; ~51 j/s |
| RTX 3060 12 Go | 18,00 Go | 0,0181 / 0,140 | 59 % | 18,1 % | 58 (87 Mo) | ~29 [17 ; 36] | 11,03 Go : 0,0536 / 0,296 ; ~51 j/s |
| RTX 5070 12 Go | 14,00 Go | 0,0319 / 0,196 | 80 % | 5,3 % | 17 (20 Mo) | ~48 [33 ; 51] | 11,03 Go : 0,0536 / 0,296 ; ~57 j/s |
| RTX 5070 12 Go | 15,00 Go | 0,0260 / 0,177 | 74 % | 8,6 % | 27 (34 Mo) | ~43 [28 ; 48] | 11,03 Go : 0,0536 / 0,296 ; ~57 j/s |
| RTX 5070 12 Go | 18,00 Go | 0,0181 / 0,140 | 59 % | 18,1 % | 58 (87 Mo) | ~32 [18 ; 40] | 11,03 Go : 0,0536 / 0,296 ; ~57 j/s |
| RTX 4060 Ti 16 Go | 18,00 Go | 0,0181 / 0,140 | 87 % | 2,5 % | 8 (12 Mo) | ~40 [31 ; 41] | 15,00 Go : 0,0260 / 0,177 ; ~45 j/s |
| RTX 4060 Ti 16 Go | 21,00 Go | 0,0144 / 0,122 | 73 % | 9,1 % | 29 (52 Mo) | ~32 [21 ; 36] | 15,00 Go : 0,0260 / 0,177 ; ~45 j/s |
| RTX 4060 Ti 16 Go | 22,99 Go | 0,0127 / 0,116 | 66 % | 13,6 % | 44 (85 Mo) | ~27 [17 ; 32] | 15,00 Go : 0,0260 / 0,177 ; ~45 j/s |
| RTX 5060 Ti 16 Go | 18,00 Go | 0,0181 / 0,140 | 87 % | 2,5 % | 8 (12 Mo) | ~45 [34 ; 47] | 15,00 Go : 0,0260 / 0,177 ; ~51 j/s |
| RTX 5060 Ti 16 Go | 21,00 Go | 0,0144 / 0,122 | 73 % | 9,1 % | 29 (52 Mo) | ~35 [22 ; 41] | 15,00 Go : 0,0260 / 0,177 ; ~51 j/s |
| RTX 5060 Ti 16 Go | 22,99 Go | 0,0127 / 0,116 | 66 % | 13,6 % | 44 (85 Mo) | ~30 [18 ; 36] | 15,00 Go : 0,0260 / 0,177 ; ~51 j/s |

### 9.6 Modèle de vitesse — estimé, à étalonner sur le runtime

Temps d'une passe = octets lus / (bande passante × rendement) + nombre de lancements × temps par lancement.

* **Octets lus par jeton** : 8 experts routés par couche (1,007 Md de poids), plus tout ce qui est lu en entier : DeltaNet (1,007 Md),
  tête (0,509), connexions hyper (0,340), QSA (0,273), expert partagé (0,126), petits tenseurs en BF16 (0,063), chacun à son débit réel.
* **Lancements** : une matrice appliquée = un lancement ; **1 276 par jeton** (716 si le runtime regroupe les 8 experts d'une couche).
* **Étalonnage** sur les deux points de l'opérateur par machine (V1 dense : 64 et 9,6 jetons/s ; V1.5 MoE : 68 et 17 jetons/s).
  RTX 3090 : rendement 0,99, 11,8 µs par lancement ; MacBook Air M3 : rendement 1,07, 40,1 µs par lancement. Hypothèses estimées d'après les rapports du dépôt (`formic_runtime/` n'est pas dans cette branche) : V1 lit 8,99 Go
  et applique ~500 matrices par jeton ; V1.5 lit 1,57 Go et en applique ~1 100.
* **Qwen4 ressemble à V1.5, en plus marqué** : sur la 3090, 80 à 90 % du temps d'une passe est fait de lancements.
* **Spéculation MTP** : une passe traite 2 jetons (matrices denses lues une fois, experts des deux jetons, couche MTP en plus) et produit
  1 + a jetons, a = acceptation mesurée (interpolée en taille entre les élèves mesurés). Gain estimé : environ +20 à +25 % à partir de
  10 Go de cœur.
* **Intervalle** : pessimiste = temps par lancement × 1,3, sans MTP ; central = étalonné, sans MTP ; optimiste = experts regroupés et MTP.

Jetons par seconde, central [pessimiste ; optimiste], puis central avec MTP :

| Cœur | Octets lus par jeton | Acceptation MTP | RTX 3060 Ti 8 Go | RTX 3060 12 Go | RTX 4070 12 Go | RTX 5070 12 Go | RTX 4060 Ti 16 Go | RTX 5060 Ti 16 Go | RTX 3090 24 Go | MacBook Air M3 24 Go | MacBook M4 16 Go |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6,30 Go (non viable) | 1,17 Go | 68,7 % (mesurée) | tient ; ~56 [45 ; 131] ; MTP ~65 | tient ; ~54 [44 ; 124] ; MTP ~63 | tient ; ~57 [46 ; 134] ; MTP ~65 | tient ; ~59 [47 ; 142] ; MTP ~67 | tient ; ~52 [42 ; 116] ; MTP ~61 | tient ; ~56 [45 ; 131] ; MTP ~65 | tient ; ~61 [48 ; 149] ; MTP ~69 | tient ; ~16 [13 ; 37] ; MTP ~19 | tient ; ~17 [13 ; 38] ; MTP ~19 |
| 10,00 Go | 1,56 Go | 80,8 % (interpolée entre R6p3b et R11) | **ne tient pas** (−2,9 Go) | tient ; ~51 [42 ; 120] ; MTP ~64 | tient ; ~55 [44 ; 133] ; MTP ~67 | tient ; ~57 [46 ; 143] ; MTP ~70 | tient ; ~49 [40 ; 111] ; MTP ~61 | tient ; ~54 [43 ; 129] ; MTP ~66 | tient ; ~60 [47 ; 153] ; MTP ~72 | tient ; ~15 [12 ; 36] ; MTP ~19 | tient jusqu'à ~27 k jetons ; ~16 [13 ; 38] ; MTP ~20 |
| 11,03 Go | 1,67 Go | 82,4 % (mesurée) | **ne tient pas** (−3,9 Go) | tient jusqu'à ~23 k jetons ; ~51 [41 ; 118] ; MTP ~64 | tient jusqu'à ~23 k jetons ; ~54 [44 ; 132] ; MTP ~67 | tient jusqu'à ~23 k jetons ; ~57 [45 ; 142] ; MTP ~70 | tient ; ~48 [39 ; 108] ; MTP ~61 | tient ; ~53 [43 ; 127] ; MTP ~66 | tient ; ~59 [47 ; 152] ; MTP ~72 | tient ; ~15 [12 ; 35] ; MTP ~19 | **ne tient pas** (−0,5 Go) |
| 14,00 Go | 1,97 Go | 83,9 % (interpolée entre R11 et R15) | **ne tient pas** (−6,9 Go) | **ne tient pas** (−2,6 Go) | **ne tient pas** (−2,6 Go) | **ne tient pas** (−2,6 Go) | tient ; ~45 [38 ; 101] ; MTP ~59 | tient ; ~51 [42 ; 121] ; MTP ~65 | tient ; ~58 [46 ; 148] ; MTP ~72 | tient ; ~14 [12 ; 33] ; MTP ~18 | **ne tient pas** (−3,5 Go) |
| 15,00 Go | 2,07 Go | 84,2 % (mesurée) | **ne tient pas** (−7,9 Go) | **ne tient pas** (−3,6 Go) | **ne tient pas** (−3,6 Go) | **ne tient pas** (−3,6 Go) | tient ; ~45 [37 ; 99] ; MTP ~58 | tient ; ~51 [41 ; 119] ; MTP ~64 | tient ; ~58 [46 ; 147] ; MTP ~71 | tient ; ~14 [12 ; 32] ; MTP ~18 | **ne tient pas** (−4,5 Go) |
| 18,00 Go | 2,35 Go | 85,9 % (mesurée) | **ne tient pas** (−10,9 Go) | **ne tient pas** (−6,6 Go) | **ne tient pas** (−6,6 Go) | **ne tient pas** (−6,6 Go) | **ne tient pas** (−2,3 Go) | **ne tient pas** (−2,3 Go) | tient ; ~57 [45 ; 144] ; MTP ~71 | **ne tient pas** (−1,8 Go) | **ne tient pas** (−7,5 Go) |
| 21,00 Go | 2,63 Go | 85,9 % (celle de R18) | **ne tient pas** (−13,9 Go) | **ne tient pas** (−9,6 Go) | **ne tient pas** (−9,6 Go) | **ne tient pas** (−9,6 Go) | **ne tient pas** (−5,3 Go) | **ne tient pas** (−5,3 Go) | tient ; ~56 [45 ; 139] ; MTP ~70 | **ne tient pas** (−4,8 Go) | **ne tient pas** (−10,5 Go) |
| 22,99 Go | 2,80 Go | 85,9 % (celle de R18) | **ne tient pas** (−15,9 Go) | **ne tient pas** (−11,6 Go) | **ne tient pas** (−11,6 Go) | **ne tient pas** (−11,6 Go) | **ne tient pas** (−7,3 Go) | **ne tient pas** (−7,3 Go) | tient ; ~55 [44 ; 137] ; MTP ~69 | **ne tient pas** (−6,8 Go) | **ne tient pas** (−12,5 Go) |

Repères de l'opérateur : RTX 3090 : V1 64, V1.5 68 jetons/s ; MacBook Air M3 : V1 9,6, V1.5 17 ; RTX 3060 Ti 8 Go : V1 27.
Au plus gros cœur qui tient, Formic V2 est estimé à ~56 jetons/s sur la 3090 sans MTP, ~70 avec, ~139 si le runtime
regroupe aussi les experts ; à ~14, ~18 et ~32 sur le MacBook Air M3. Sans spéculation ni regroupement, il ne ferait donc pas mieux que
V1.5 ; avec le MTP il est au niveau ou légèrement devant ; le regroupement des experts est ce qui donnerait un vrai écart. Ces
écarts dépendent du runtime, pas de la quantification : la taille ne change la vitesse que de quelques pour cent.

## 10. Écarts au mandat et limites

* **Critère.** La règle enregistrée n'a pas été modifiée. Le plancher de 0,55 de la KL agentique tout jeton a été signalé à
  l'opérateur à 21:27 UTC ; sa réponse (00:34 UTC) laisse le choix à l'agent et rappelle le but : la KL la plus basse sur l'ensemble
  du modèle, et en particulier sur l'agentique. La KL des jetons écrits est rapportée partout à côté.
* **Modèle de mémoire corrigé à 04:20 UTC** (Go décimaux → Gio, § 9.5) : deux messages envoyés à l'opérateur avant cette heure donnaient
  des seuils trop prudents. Aucune mesure n'est touchée.
* **Modèle de vitesse corrigé à 04:52 UTC** : les octets lus par jeton reposaient sur le coût « idéal » affiché par la passe, faux
  au-delà de ~8 bpw (connexions hyper des cœurs de 18 Go et plus) ; remplacé par les débits réels des manifestes. Les journaux et
  `variant_R*.json` gardent ce coût idéal erroné (`ideal_bykind.hc`) : seuls les octets réels font foi, partout dans ce rapport.
* **Point de 6,3 Go refait.** La première passe à cette taille (R6p3) avait poussé la tête de sortie à 1,32 bpw pour fermer le budget :
  à ~1,2 bpw les experts coûtent ~2,5 % de plus que l'estimation étalonnée à 11 Go, et la tête absorbe le reliquat. Ce point sort de la
  grille (KL globale 1,23, 6 % d'appels valides : il mesurait surtout cette tête écrasée) ; il est remplacé par R6p3b, même budget, plan
  recalé sur la première passe. Aux autres tailles l'écart est de l'autre signe et petit : la tête finit jusqu'à 0,6 bit au-dessus de
  son débit nominal (`RECETTE_LUMEN_FORMIC_V2.md` § 4 bis).
* **La tête absorbe le reliquat du budget dans toutes les variantes** : son débit réel va de 3,01 bpw (V3c) à 3,58 bpw (V1), pour
  3,15 dans T0. Les comparaisons restent à octets réels égaux, mais l'attribution fine d'un gain à un seul levier en est un peu
  brouillée : une part du gain de V1 et V1b sur la KL globale (tête à 3,5 à 3,6 bpw) vient de la tête. La KL agentique tout jeton, qui
  décide dans la règle, n'y est presque pas sensible (tête remise au professeur dans T0 : −0,8 %).
* **Budget des variantes** : écart de 0,071 % en faveur des variantes contre T0 avant 23:50 UTC (réserve des petits tenseurs),
  corrigé ensuite ; voir `results/decisions_log.md`.
* **Plan factoriel** : les variantes ont été mesurées contre T0 (et contre la variante de même calibration pour V5, V7), puis la
  combinaison contre chaque variante retenue, au lieu de changer de référence à chaque étape.
* **Contexte long** : fenêtres plafonnées à 12 288 jetons (mémoire de l'attention de référence) ; le mandat demandait jusqu'à 32 k.
* **Confirmation des tailles de la grille** : lue pour toutes les tailles (une fois, à la fin), et pas seulement pour la taille
  retenue, puisque la taille n'est pas encore choisie.
* **Téléchargements** : noyaux compilés récupérés par le paquet `kernels` au premier chargement (~826 Mo, jamais chargés, désactivés
  ensuite) ; `tiktoken` et `pillow` installés ; deux jeux de trajectoires d'agents nouveaux, lus en flux (bien moins de 5 Go).
* **Concurrent** : aucun GGUF Unsloth téléchargé ni mesuré (accord de l'opérateur requis, chargeur à écrire).
* **Disjonction dev / conf** : par identifiant de source et par dépôt de code pour les trajectoires ; les sessions à outils simulés
  de dev et de conf tirent leurs fichiers et articles de réserves distinctes.
* **Vision** : 8 images synthétiques ; ce n'est pas une évaluation.
* **Une seule graine** partout ; les intervalles ne couvrent que le tirage des fenêtres. Diagnostics par famille sur une partie de la
  sélection. Le fond agentique (0,55) et le bruit des jetons écrits (0,015) sont mesurés sur un tiers des fenêtres agentiques, avec une
  perturbation de lot : ce sont des repères, pas des bornes exactes.
* **Appels d'outil** : contrôle de format sur des tâches à un tour ; le BF16 n'y obtient que 56,9 % d'arguments « attendus », ce qui
  mesure autant le jeu que le modèle. Aucune tâche d'agent de bout en bout.
* **Aucun runtime** : toutes les vitesses sont des estimations étalonnées sur deux points de deux autres modèles.
* **Poussé hors du pod** : la branche `formic-v2` sur GitHub, sur instruction de l'opérateur (code, documents, résultats, journaux ;
  ni poids ni données tierces).
* **Disque** : `/workspace` est sur le disque du conteneur ; les paquets n'existent plus, seuls leurs manifestes sont archivés.

## 11. Ce qui est écrit mais pas exécuté

* `jobs/090_V6_couv.py` : témoin avec une calibration brute doublée (`cal_w2`, 1 280 documents), prévue parce que 6,4 % des experts
  étaient sous le seuil de couverture. Repoussée (une calibration de 1 593 documents ne tient pas en mémoire dans la recette : son
  résultat n'aurait pas pu y entrer), puis retirée de la file après le gel.
* `jobs/038_R8p5.py` (cœur de 8,5 Go) : remplacé par les points à 15 et 23 Go.
* Pistes avec apprentissage (codes, pas, distillation des experts, adaptateurs) : **interdites par le mandat**, seulement décrites et
  chiffrées dans `PLAN_ADAPTATION_LUMEN_V2.md` § 6 et `ANALYSE_ARCHITECTURE_QWEN4.md` § 6.
* Rangement de la table PLE pour un accès direct sur SSD : décrit dans la grille, non écrit.

## 12. Heures de pod et budget

Tarif 2,72 $/h, crédit 40 $. Journal complet : `results/budget_pod.json`. L'entrée de 01:57 compte 13 variantes : ce sont 13 jobs pour
14 variantes (V5a et V5b partagent un job).

| Heure (UTC) | Étape | Heures écoulées | Dépense estimée | Crédit restant estimé |
|---|---|---:|---:|---:|
| 12-04 20:10 | C0 début (lecture du mandat, relevé du pod) | 0,30 | 0,8 $ | 39,2 $ |
| 12-04 20:42 | C0 terminé ; données étape 1 et calibration témoin construites ; génération du professeur en cours ; critères enregistrés | 0,83 | 2,3 $ | 37,7 $ |
| 12-04 20:53 | protocole P-Q assemblé ; caches du professeur, fumée, blocs fixes, règle PLE en file | 1,03 | 2,8 $ | 37,2 $ |
| 12-04 21:26 | diagnostic de sensibilité des segments lus terminé ; témoin T0 lancé | 1,58 | 4,3 $ | 35,7 $ |
| 12-04 21:52 | T0 mesuré (passe 515 s, cœur 11,019 Go, relecture OK) ; diagnostic par famille en cours | 2,01 | 5,5 $ | 34,5 $ |
| 12-04 22:40 | T0, diagnostic, V1-hc (retenue), V2-cal (retenue) mesurés | 2,80 | 7,6 $ | 32,4 $ |
| 12-04 23:22 | V4-spec (non retenue), contrôle Vision, V1b-hc6 (retenue) mesurés | 3,50 | 9,5 $ | 30,5 $ |
| 12-05 00:17 | V3a (retenue), V3b, V3c (non retenues) mesurées ; V2b en cours | 4,43 | 12,0 $ | 28,0 $ |
| 12-05 00:58 | V2b (retenue), V2c (égale à V2b) mesurées ; réponse de l'opérateur reçue ; V5, V7, V8, V3d en file | 5,10 | 13,9 $ | 26,1 $ |
| 12-05 01:57 | phase C terminée côté variantes (13 variantes mesurées) ; recette R arrêtée ; R11 et grille en file | 6,08 | 16,6 $ | 23,4 $ |
| 12-05 02:31 | R11 mesurée ; sélection gelée 02:30 UTC ; confirmation lue (T0, R11) ; recette écrite | 6,65 | 18,1 $ | 21,9 $ |
| 12-05 02:42 | branche formic-v2 poussée sur GitHub (49a3041) sur instruction de l'opérateur ; grille en cours | 6,83 | 18,6 $ | 21,4 $ |
| 12-05 03:47 | grille : R10, R14, R21 mesurées sur la sélection ; R18 et R6p3 à suivre | 7,92 | 21,6 $ | 18,4 $ |
| 12-05 04:22 | grille : R18 mesurée ; seuils mémoire corrigés (Gio) ; points ajoutés à 15 et 23 Go ; R6p3 en cours | 8,51 | 23,1 $ | 16,9 $ |
| 12-05 04:47 | grille : R6p3 mesurée (non viable) ; R15 et R23 en file ; rédaction de la grille et du rapport | 8,93 | 24,3 $ | 15,7 $ |
| 12-05 05:05 | grille : R15 mesurée sur la sélection ; R23 à suivre ; documents prêts à assembler | 9,23 | 25,1 $ | 14,9 $ |
| 12-05 05:42 | grille : R23 mesurée ; R6p3b (6,3 Go refait, tête au nominal) en cours | 9,84 | 26,8 $ | 13,2 $ |
| 12-05 06:11 | fin du travail GPU ; grille de 8 tailles, rapport et recette assemblés ; archive d'export et push en cours | 10,31 | 28,1 $ | 11,9 $ |
| 12-05 06:12 | clôture : commit fc0ef10 poussé sur origin/formic-v2 ; archive d'export produite ; le pod peut être arrêté | 10,34 | 28,1 $ | 11,9 $ |

Ordres de grandeur mesurés : chargement du professeur 15 s ; passe complète 8,6 min (témoin) à 13,5 min (recette, connexions hyper
quantifiées et calibration de 793 documents) ; une variante évaluée 14 à 19 min ; une taille de la grille ~24 min.

## 13. Ce qui reste à faire

1. **Choisir la ou les tailles cibles** (opérateur), puis produire les paquets finaux : ~25 min de GPU par taille avec ce code, plus
   l'assemblage (table PLE, Vision, manifeste, somme de contrôle). Les paquets de la grille n'ont pas été conservés.
2. **Runtime** (mandat suivant) : Gated DeltaNet, QSA et son indexeur, connexions hyper, lecture de la table PLE en RAM ou sur SSD,
   spéculation MTP, regroupement des 8 experts d'une couche. Mesurer alors les vitesses : le modèle de ce rapport donne les deux
   constantes à étalonner (rendement, temps par lancement) et dit où est le temps. Tester aussi le mode hybride (§ 9.5), qui décide
   du sort des cartes de 8 Gio et permettrait un cœur plus gros sur les cartes de 12 et 16 Gio.
3. **Valider la mémoire réelle** sur une carte de 12 Gio et sur le MacBook Air M3 avant de figer les tailles de 11 et 15 Go : les
   marges estimées sont de quelques centaines de Mo.
4. **Concurrent** : mesurer un GGUF Unsloth sur P-Q, si l'opérateur l'autorise (téléchargement de 23 à 36 Go et chargeur à écrire).
5. **Agentique de bout en bout** : exécuter de vraies tâches d'agent avec le paquet choisi ; la KL ne les remplace pas.
6. **Contexte au-delà de 12 288 jetons** : demande un graphe d'évaluation moins gourmand que l'attention de référence.

## Annexe — ce qui a tourné et où sont les preuves

Les journaux des jobs sont dans `pod_artifacts/logs/` sous le nom qu'ils portaient dans la file (parfois différent du nom du script).

| Étape | Script | Résultat | Fichiers |
|---|---|---|---|
| Vérification du pod, produit BF16 | `jobs/001_c0_verif.py` | conforme | `results/env.json`, `results/c0_verif.json` |
| Inventaire des tenseurs | `jobs/000_inventaire_entetes.py`, `jobs/011_inventaire.py` | 56,82 Mds de poids | `results/checkpoint_headers_qwen4.json`, `results/inventaire_qwen4.json` |
| Données, protocole P-Q | `data/*.py` | 150 + 154 fenêtres, 5 calibrations | `results/protocol_pq.json` |
| Sessions écrites par le BF16 | `jobs/002_teacher_gen.py`, `jobs/009_teacher_gen_cal.py` | 104 sessions d'évaluation, 66 de calibration | journaux |
| Cache du professeur | `jobs/003_teacher_cache.py` | états finaux aux positions notées | `results/teacher_cache.json` |
| Blocs fixes (MTP, Vision) | `jobs/005_fixed_blocks.py` | 429 Mo et 279 Mo, relus | `results/fixed_blocks.json` |
| Règle de la table PLE | `jobs/006_ple_regle.py` | un pas global, 4 bits | `results/ple_regle_criblage.json`, `results/ple_choice.json` |
| Plancher numérique | `jobs/010_diag_sensibilite_lue.py` | 0,553 / 0,015 | `results/diag_sensibilite_lue.json` |
| Témoin T0 | `jobs/007_T0.py` | § 5 | `results/variant_T0.json`, `results/pq_dev_T0.json`, `results/toolcalls_T0.json`, `results/budget_reference.json` |
| Diagnostic par famille | `jobs/008_diag.py` | § 6 | `results/diag_T0.json` |
| 14 variantes | `jobs/012` à `jobs/021d` | § 7 | `results/variant_V*.json`, `results/pq_dev_V*.json`, `results/compare_*_dev.json` |
| MTP avec le professeur | `jobs/023_mtp_professeur.py` | 87,1 % ; 86,9 % à 4 bpw | `results/mtp_acceptance_professeur.json` |
| MTP avec les élèves de la grille | `jobs/039_mtp_eleve_template.py` (`036b`, `037b`, `038c`, `038f`) | § 9.3 | `results/mtp_acceptance.json` |
| Vision | `jobs/040_vision.py` | § 9.4 | `results/vision_check.json`, `results/vision_R11.json` |
| Recette R, table PLE, MTP | `jobs/032_R11.py` | § 8, § 9.2, § 9.3 | `results/recette_R.json`, `results/variant_R11.json`, `results/ple_courbe.json`, `results/mtp_acceptance.json` |
| Gel et confirmation | `jobs/062_gel.py` | § 8 | `results/selection.lock.json`, `results/confirmation_T0_R11.json`, `pod_artifacts/sealed/` |
| Grille (7 autres tailles ; 6,3 Go refait) | `jobs/033` à `jobs/038e` | § 9.1 | `results/variant_R*.json`, `results/pq_dev_R*.json`, `results/toolcalls_R*.json`, `results/confirmation_R11_*.json` |
| Mémoire et vitesse | `jobs/050_vitesse.py` | § 9.5, § 9.6 | `results/vitesse.json` |
| Tableaux et documents | `jobs/060_tables.py`, `jobs/061_grille.py`, `jobs/063_assemble_docs.py` | ce rapport, la grille | `results/grille_tables.json`, `docs_gabarits/` |
