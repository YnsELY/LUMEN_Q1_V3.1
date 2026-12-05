# Formic V2 — paquet final (cœur de 14 Go) et classement contre les GGUF publics

Suite de la campagne, 5 décembre 2026, sur instruction de l'opérateur : produire le paquet à cœur de 14 Go, mesurer sa KL sur un
corpus (globale, prose, code, agentique), puis mesurer quatre quantifications publiques sur le même corpus et les classer.
Tous les nombres sont **mesurés** sur le pod, sauf ceux marqués « estimé » ou « publié ». Plus une KL est basse, plus le modèle est
fidèle au BF16.

## 1. Réponse courte

Le paquet est construit, relu depuis ses fichiers et archivé. Sur le même corpus (304 fenêtres, 871 143 positions notées), **Formic V2
est premier à taille égale et deuxième sur cinq au classement général** : seul un GGUF plus gros de 23 % fait mieux.

| Rang | Modèle | Cœur (Go) | KL globale | KL prose | KL code | KL agentique |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Unsloth UD-IQ3_XXS | 17,21 | 0,177 | 0,065 | 0,047 | 0,761 |
| 2 | **Formic V2 (LUMEN), cœur 14 Go** | **14,00** | **0,199** | **0,085** | **0,064** | **0,802** |
| 3 | Unsloth UD-IQ2_S | 14,02 | 0,256 | 0,116 | 0,091 | 0,972 |
| 4 | IsValorum APEX MiniPlus V3 | 15,21 | 0,264 | 0,121 | 0,098 | 0,985 |
| 5 | bartowski IQ2_S | 13,03 | 0,417 | 0,258 | 0,205 | 1,246 |

* **À taille égale, Formic V2 est devant.** Unsloth UD-IQ2_S a le même cœur (14,02 Go). Sa KL est 1,28 fois celle de Formic V2 en
  global [1,27 ; 1,30], 1,36 fois en prose, 1,41 fois en code et 1,21 fois en agentique [1,20 ; 1,23]. Autrement dit, à octets égaux,
  Formic V2 retire 22 % de la KL globale et 17 % de la KL agentique.
* **Un GGUF plus gros reprend l'avantage.** Unsloth UD-IQ3_XXS pèse 3,2 Go de plus. Sa KL globale est plus basse de 11 % [10 ; 12] et
  sa KL agentique de 5 % [4 ; 6]. C'est le seul des quatre à passer devant.
* **L'avantage de LUMEN vaut environ 2 Go.** Le point « 15 Go » de la grille (même recette, mesuré cette nuit) arrive presque au niveau
  de ce GGUF de 17,2 Go : même KL agentique (× 1,004 [0,998 ; 1,011]), KL globale 1,4 % plus haute [0,5 ; 2,3], KL code 12 % plus haute,
  et 8 % de moins [4 ; 12] sur les jetons que le modèle écrit en session d'agent. Par interpolation de la grille (**estimé**), les GGUF
  Unsloth ont besoin de 13 à 15 % d'octets de plus que Formic V2 pour la même KL globale.
* **Appels d'outil** (246 tâches) : tous sont au niveau du BF16 (56 à 61 % d'appels valides, pour 56,9 %), sauf bartowski IQ2_S
  (45,9 %). Ce contrôle ne départage pas Formic V2 des GGUF Unsloth.

## 2. Ce qu'il faut en retenir pour la suite

* **Sur les machines visées, le GGUF qui passe devant ne tient pas en entier.** Un cœur de 17,2 Go dépasse la mémoire GPU d'un MacBook
  Air M3 24 Go (~16,2 Go utilisables à 4 000 jetons de contexte) et celle d'une carte de 16 Go (~15,7 Go) : ce sont des **estimations**
  de la grille, aucun runtime n'ayant tourné. Dans la classe de taille qui y tient, Formic V2 est le plus fidèle des cinq modèles mesurés.
* **Ce que donnerait un cœur de 15 Go.** Il ramènerait Formic V2 au niveau du GGUF de 17,2 Go (même KL agentique, KL globale 1,4 % plus
  haute : mesuré sur le point 15 Go de la grille), avec 2,2 Go de moins que lui. Sur le MacBook Air, la marge à 32 000 jetons de contexte
  passerait de 1,6 Go à 0,6 Go (estimé). Ce document ne remet pas en cause votre choix de 14 Go ; il chiffre seulement l'autre option
  (environ 30 minutes de GPU).
* **Plus de bits dans les experts ne suffit pas.** APEX MiniPlus V3 donne 3,25 bits par poids aux experts, contre 2,85 pour Unsloth
  UD-IQ2_S, et son cœur est plus gros de 1,2 Go sans même contenir de MTP ; sa KL globale est pourtant 3 % plus haute [2 ; 4]. La cause n'a pas été étudiée. Les
  bits par famille de chaque fichier sont au § 3.
* **Recoupement avec un chiffre publié.** La fiche de bartowski annonce pour son IQ2_S une KL moyenne de 0,357 contre le BF16, mesurée
  avec llama.cpp sur `wiki.test.raw` (**publié**). Nous mesurons 0,264 sur notre domaine encyclopédique. Corpus et longueur de contexte
  diffèrent, donc les deux nombres ne se comparent pas directement ; ils sont du même ordre, et notre mesure n'est pas plus sévère que
  la sienne.

## 3. Tableaux complets

Le « cœur » est tout le fichier sauf la table PLE (c'est ce qui doit tenir en mémoire GPU). APEX MiniPlus V3 livre son bloc MTP dans un
fichier séparé de 1,20 Go, non compté ici ; les quatre autres l'incluent.

### Corpus entier (304 fenêtres : sélection + confirmation)

| Rang | Modèle | Cœur (Go) | Avec la table PLE (Go) | KL globale [IC 95 %] | KL prose | KL code | KL agentique [IC 95 %] | KL des jetons écrits (agentique) | Top-1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Unsloth UD-IQ3_XXS | 17,21 | 28,74 | 0,177 [0,170 ; 0,186] | 0,065 | 0,047 | 0,761 [0,722 ; 0,797] | 0,0295 | 82,3 % |
| 2 | **Formic V2 (LUMEN), cœur 14 Go** | 14,00 | 24,24 | 0,199 [0,191 ; 0,209] | 0,085 | 0,064 | 0,802 [0,762 ; 0,841] | 0,0330 | 81,7 % |
| 3 | Unsloth UD-IQ2_S | 14,02 | 25,54 | 0,256 [0,246 ; 0,267] | 0,116 | 0,091 | 0,972 [0,930 ; 1,013] | 0,0425 | 78,5 % |
| 4 | IsValorum APEX MiniPlus V3 | 15,21 (sans MTP) | 26,73 | 0,264 [0,253 ; 0,276] | 0,121 | 0,098 | 0,985 [0,941 ; 1,027] | 0,0523 | 78,5 % |
| 5 | bartowski IQ2_S | 13,03 | 24,55 | 0,417 [0,401 ; 0,435] | 0,258 | 0,205 | 1,246 [1,196 ; 1,294] | 0,0959 | 74,2 % |

Rapport de la KL de chaque GGUF à celle de Formic V2 sur les mêmes fenêtres (1,00 = égal ; 2,00 = deux fois plus d'écart au BF16) [IC 95 % apparié] :

| Modèle | KL globale | KL prose | KL code | KL agentique | Jetons écrits (agentique) |
|---|---:|---:|---:|---:|---:|
| Unsloth UD-IQ3_XXS | × 0,89 [0,88 ; 0,90] | × 0,76 [0,74 ; 0,78] | × 0,74 [0,70 ; 0,78] | × 0,95 [0,94 ; 0,96] | × 0,89 [0,85 ; 0,94] |
| Unsloth UD-IQ2_S | × 1,28 [1,27 ; 1,30] | × 1,36 [1,32 ; 1,40] | × 1,41 [1,31 ; 1,50] | × 1,21 [1,20 ; 1,23] | × 1,29 [1,22 ; 1,36] |
| IsValorum APEX MiniPlus V3 | × 1,32 [1,31 ; 1,34] | × 1,42 [1,38 ; 1,47] | × 1,53 [1,45 ; 1,62] | × 1,23 [1,22 ; 1,24] | × 1,59 [1,50 ; 1,68] |
| bartowski IQ2_S | × 2,09 [2,05 ; 2,13] | × 3,03 [2,93 ; 3,13] | × 3,19 [2,96 ; 3,46] | × 1,55 [1,53 ; 1,58] | × 2,91 [2,75 ; 3,06] |

### Moitié de sélection (150 fenêtres)

| Rang | Modèle | Cœur (Go) | Avec la table PLE (Go) | KL globale [IC 95 %] | KL prose | KL code | KL agentique [IC 95 %] | KL des jetons écrits (agentique) | Top-1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Unsloth UD-IQ3_XXS | 17,21 | 28,74 | 0,174 [0,163 ; 0,186] | 0,068 | 0,053 | 0,739 [0,676 ; 0,794] | 0,0287 | 82,7 % |
| 2 | **Formic V2 (LUMEN), cœur 14 Go** | 14,00 | 24,24 | 0,196 [0,184 ; 0,210] | 0,087 | 0,075 | 0,774 [0,708 ; 0,834] | 0,0319 | 82,1 % |
| 3 | Unsloth UD-IQ2_S | 14,02 | 25,54 | 0,254 [0,239 ; 0,271] | 0,120 | 0,105 | 0,947 [0,880 ; 1,006] | 0,0410 | 78,9 % |
| 4 | IsValorum APEX MiniPlus V3 | 15,21 (sans MTP) | 26,73 | 0,261 [0,246 ; 0,279] | 0,125 | 0,109 | 0,958 [0,885 ; 1,023] | 0,0511 | 78,9 % |
| 5 | bartowski IQ2_S | 13,03 | 24,55 | 0,415 [0,391 ; 0,443] | 0,263 | 0,229 | 1,208 [1,126 ; 1,281] | 0,0914 | 74,6 % |

Rapport de la KL de chaque GGUF à celle de Formic V2 sur les mêmes fenêtres (1,00 = égal ; 2,00 = deux fois plus d'écart au BF16) [IC 95 % apparié] :

| Modèle | KL globale | KL prose | KL code | KL agentique | Jetons écrits (agentique) |
|---|---:|---:|---:|---:|---:|
| Unsloth UD-IQ3_XXS | × 0,89 [0,87 ; 0,90] | × 0,77 [0,75 ; 0,80] | × 0,71 [0,67 ; 0,75] | × 0,95 [0,94 ; 0,96] | × 0,90 [0,84 ; 0,96] |
| Unsloth UD-IQ2_S | × 1,29 [1,27 ; 1,31] | × 1,37 [1,33 ; 1,42] | × 1,41 [1,30 ; 1,51] | × 1,22 [1,20 ; 1,25] | × 1,28 [1,19 ; 1,38] |
| IsValorum APEX MiniPlus V3 | × 1,33 [1,31 ; 1,35] | × 1,43 [1,37 ; 1,48] | × 1,46 [1,40 ; 1,51] | × 1,24 [1,22 ; 1,26] | × 1,60 [1,46 ; 1,76] |
| bartowski IQ2_S | × 2,11 [2,05 ; 2,18] | × 3,01 [2,91 ; 3,13] | × 3,07 [2,86 ; 3,25] | × 1,56 [1,51 ; 1,61] | × 2,86 [2,64 ; 3,10] |

### Moitié de confirmation (154 fenêtres)

| Rang | Modèle | Cœur (Go) | Avec la table PLE (Go) | KL globale [IC 95 %] | KL prose | KL code | KL agentique [IC 95 %] | KL des jetons écrits (agentique) | Top-1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Unsloth UD-IQ3_XXS | 17,21 | 28,74 | 0,181 [0,169 ; 0,193] | 0,062 | 0,042 | 0,780 [0,727 ; 0,831] | 0,0304 | 82,0 % |
| 2 | **Formic V2 (LUMEN), cœur 14 Go** | 14,00 | 24,24 | 0,202 [0,190 ; 0,215] | 0,083 | 0,054 | 0,825 [0,768 ; 0,879] | 0,0341 | 81,3 % |
| 3 | Unsloth UD-IQ2_S | 14,02 | 25,54 | 0,258 [0,244 ; 0,272] | 0,111 | 0,076 | 0,994 [0,935 ; 1,051] | 0,0442 | 78,2 % |
| 4 | IsValorum APEX MiniPlus V3 | 15,21 (sans MTP) | 26,73 | 0,266 [0,251 ; 0,282] | 0,118 | 0,088 | 1,008 [0,949 ; 1,065] | 0,0536 | 78,1 % |
| 5 | bartowski IQ2_S | 13,03 | 24,55 | 0,419 [0,398 ; 0,443] | 0,253 | 0,181 | 1,279 [1,213 ; 1,344] | 0,1008 | 73,8 % |

Rapport de la KL de chaque GGUF à celle de Formic V2 sur les mêmes fenêtres (1,00 = égal ; 2,00 = deux fois plus d'écart au BF16) [IC 95 % apparié] :

| Modèle | KL globale | KL prose | KL code | KL agentique | Jetons écrits (agentique) |
|---|---:|---:|---:|---:|---:|
| Unsloth UD-IQ3_XXS | × 0,89 [0,88 ; 0,91] | × 0,75 [0,72 ; 0,78] | × 0,77 [0,72 ; 0,84] | × 0,95 [0,94 ; 0,95] | × 0,89 [0,82 ; 0,97] |
| Unsloth UD-IQ2_S | × 1,28 [1,25 ; 1,30] | × 1,34 [1,28 ; 1,40] | × 1,40 [1,25 ; 1,59] | × 1,20 [1,18 ; 1,23] | × 1,29 [1,20 ; 1,39] |
| IsValorum APEX MiniPlus V3 | × 1,32 [1,29 ; 1,34] | × 1,42 [1,36 ; 1,49] | × 1,61 [1,46 ; 1,79] | × 1,22 [1,21 ; 1,24] | × 1,57 [1,47 ; 1,69] |
| bartowski IQ2_S | × 2,08 [2,02 ; 2,13] | × 3,05 [2,88 ; 3,20] | × 3,34 [2,87 ; 3,89] | × 1,55 [1,52 ; 1,59] | × 2,95 [2,73 ; 3,18] |

### Les huit domaines, corpus entier (KL)

| Modèle | agentic | reasoning | code | math | conversation | multilingual | encyclopedic | long |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsloth UD-IQ3_XXS | 0,761 | 0,220 | 0,047 | 0,043 | 0,121 | 0,096 | 0,064 | 0,066 |
| **Formic V2 (LUMEN), cœur 14 Go** | 0,802 | 0,239 | 0,064 | 0,057 | 0,135 | 0,129 | 0,084 | 0,086 |
| Unsloth UD-IQ2_S | 0,972 | 0,318 | 0,091 | 0,068 | 0,197 | 0,170 | 0,116 | 0,116 |
| IsValorum APEX MiniPlus V3 | 0,985 | 0,318 | 0,098 | 0,088 | 0,197 | 0,180 | 0,124 | 0,119 |
| bartowski IQ2_S | 1,246 | 0,455 | 0,205 | 0,172 | 0,359 | 0,385 | 0,264 | 0,252 |

### Où vont les bits (bits par poids, mesuré dans les fichiers)

| Modèle | experts | expert partagé | DeltaNet | QSA | connexions hyper | tête | embeddings | table PLE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Formic V2 (LUMEN), cœur 14 Go** | 2,91 | 4,84 | 4,83 | 4,81 | 6,83 | 5,35 | 3,89 | 4,00 |
| Unsloth UD-IQ2_S | 2,85 | 5,50 | 5,02 | 6,56 | 7,55 | 5,50 | 4,50 | 4,50 |
| bartowski IQ2_S | 2,50 | 8,42 | 5,00 | 5,15 | 7,41 | 8,50 | 8,50 | 4,50 |
| IsValorum APEX MiniPlus V3 | 3,25 | 5,50 | 4,75 | 5,83 | 8,50 | 6,56 | 4,50 | 4,50 |
| Unsloth UD-IQ3_XXS | 3,52 | 8,50 | 7,05 | 8,50 | 8,50 | 6,56 | 4,50 | 4,50 |

### Courbe de Formic V2 (points de la grille, même recette, corpus entier) et taille équivalente de chaque GGUF

| Cœur Formic V2 (Go) | 10,00 | 11,03 | 14,00 | 15,00 | 18,00 | 21,00 | 22,99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KL globale | 0,365 | 0,300 | 0,199 | 0,180 | 0,142 | 0,126 | 0,120 |
| KL agentique | 1,103 | 0,989 | 0,802 | 0,764 | 0,679 | 0,638 | 0,622 |
| KL des jetons écrits (agentique) | 0,0706 | 0,0550 | 0,0330 | 0,0271 | 0,0183 | 0,0149 | 0,0135 |

Taille de cœur à laquelle Formic V2 donne la même KL que le GGUF (**estimé** : interpolation entre deux points mesurés de la grille) :

| GGUF | Son cœur (Go) | Cœur Formic V2 de même KL globale (Go) | Octets en plus chez le GGUF | Cœur Formic V2 de même KL agentique (Go) |
|---|---:|---:|---:|---:|
| Unsloth UD-IQ3_XXS | 17,21 | 15,17 | +13 % | 15,11 |
| Unsloth UD-IQ2_S | 14,02 | 12,19 | +15 % | 11,26 |
| IsValorum APEX MiniPlus V3 | 15,21 | 11,97 | +27 % | 11,08 |
| bartowski IQ2_S | 13,03 | < 10,00 | — | < 10,00 |

### Appels d'outil (246 tâches)

| Modèle | Appel bien formé | Bon outil | Appel valide (bon outil, arguments conformes) | Même appel que le BF16 |
|---|---:|---:|---:|---:|
| BF16 (professeur) | 86,6 % | 78,0 % | 56,9 % | — |
| Unsloth UD-IQ3_XXS | 90,7 % | 78,9 % | 59,8 % | 68,3 % |
| **Formic V2 (LUMEN), cœur 14 Go** | 88,6 % | 76,0 % | 59,8 % | 63,8 % |
| Unsloth UD-IQ2_S | 91,9 % | 80,9 % | 61,4 % | 65,0 % |
| IsValorum APEX MiniPlus V3 | 85,4 % | 74,0 % | 56,1 % | 61,8 % |
| bartowski IQ2_S | 70,7 % | 61,4 % | 45,9 % | 55,3 % |

## 4. Le paquet final (mesuré)

Produit par `jobs/100_F14_paquet_final.py` sous l'identifiant **F14**, avec la recette R gelée (`RECETTE_LUMEN_FORMIC_V2.md`), sans
entraînement.

| Partie | Octets réels | Bits par poids | Contrôle |
|---|---:|---:|---|
| Texte (20 894 matrices E8 et 477 petits tenseurs en BF16) | 13 570 582 878 | 3,10 | relu depuis les fichiers : 0 différence avec les poids évalués |
| Bloc MTP | 429 417 724 | 3,99 | relu : 0 différence |
| **Cœur (texte + MTP), à tenir en mémoire GPU** | **14 000 000 602** | 3,12 | |
| Table PLE, un pas pour toute la table | 10 237 681 820 | 4,00 | 17 fragments sur 128 relus : 0 différence |
| Tour Vision | 279 681 901 | 5,00 | relue : 0 différence |
| **Total** | **24 517 364 323** | 3,45 | |

* **Même paquet que le point « 14 Go » de la grille** : les 21 371 fichiers du cœur ont le même SHA-256 que ceux du point R14 mesuré
  dans la nuit (`results/paquet_final_F14.json`, `identite_R14`). La recette se reproduit donc au bit près, et les KL de la grille à
  14 Go sont celles de ce paquet.
* Les blocs MTP et Vision ont été réécrits pour ce paquet. Ils font 82 301 et 301 167 octets de plus que ceux du 4 décembre
  (`results/fixed_blocks.json`) : le cœur écrit fait 14 000 000 602 octets, la grille comptait 13 999 918 301. Cause probable, non
  vérifiée : la table de coût corrigée le 5 décembre (`fq.set_limit`) déplace légèrement le pas trouvé par bissection.
* **Acceptation du MTP quantifié avec ce cœur : 85,3 %** (1,85 jeton par passe ; appels d'outil 94,4 %, conversation 73,6 %,
  raisonnement 83,4 %). La grille n'avait qu'une valeur interpolée à 14 Go (83,9 %). L'acceptation a été mesurée avec le pas MTP du
  4 décembre (0,25822) ; le paquet écrit 0,25808 (écart de 0,05 %).
* **Appels d'outil** (246 tâches) : voir § 3.
* **Où il est** : `/workspace/export/formic_v2_coeur14go/` sur le pod : `coeur.tar` (13,59 Go), `table_ple_4bits.tar` (10,24 Go),
  `annexes.tar` (0,74 Go : MTP, Vision, configuration et tokenizer d'origine, codec, documents), `SHA256SUMS.txt`, `LISEZMOI.md`,
  `verifier.py`. Les trois sommes SHA-256 ont été revérifiées après écriture. **Ce dossier est sur le disque du conteneur : il disparaît
  à l'arrêt du pod.** Les poids ne sont pas sur GitHub.

## 5. Méthode de la comparaison

* **Même corpus, même professeur, même graphe pour tous.** Le protocole P-Q de la campagne : 150 fenêtres de sélection et 154 de
  confirmation (304 au total), huit domaines, professeur `Qwen/Qwen4-35B-A3B` en BF16 dans le graphe PyTorch de Transformers 5.26.0. La
  KL est exacte sur les 248 320 jetons du vocabulaire, à chaque position notée.
* **Définitions.** KL globale = moyenne des KL des huit domaines. **KL prose = moyenne des domaines « encyclopedic » (Wikipédia) et
  « long » (documents longs)** : le texte suivi, hors dialogue. KL code et KL agentique = domaines du même nom. Les intervalles sont des
  IC 95 % par bootstrap des fenêtres, stratifié par domaine ; les rapports entre deux modèles sont appariés (mêmes fenêtres).
* **Comment un GGUF est mesuré** (`lab/gguf_load.py`, `lab/gguf_deq.py`, `jobs/110_gguf_template.py`). Chaque tenseur quantifié du
  fichier est déquantifié par l'implémentation de référence de llama.cpp (paquet Python `gguf` 0.19.0), remis dans la disposition du
  checkpoint d'origine, comparé au poids du professeur, puis écrit dans le modèle. La table PLE du GGUF remplace celle du professeur.
  Les tenseurs que le GGUF stocke sans perte (normes, routeurs, indexeur…) gardent la valeur du professeur ; l'égalité est vérifiée
  pour ceux dont la disposition est connue. Ensuite le modèle passe exactement les mêmes fenêtres que Formic V2.
* **Garde-fou sur l'appariement des tenseurs.** Un tenseur mal apparié donne une erreur relative proche de 1,4 ; une quantification de
  2 à 8 bits donne de 0,5 à 0,004. Le chargement s'arrête si un tenseur dépasse 0,8. Les erreurs relatives par famille et par type sont
  dans `results/gguf_<nom>.json`. Trois conventions du convertisseur GGUF ont dû être établies sur les fichiers : les deux moitiés des
  experts (`gate` puis `up`), l'ordre des 32 têtes DeltaNet (« paires puis impaires »), et les normes des connexions hyper (le GGUF
  stocke le gain, le checkpoint stocke le gain moins un).
* **Tailles comparées.** « Cœur » = tout le fichier sauf la table PLE : en-tête, texte et bloc MTP quand il est dans le fichier. C'est
  ce qui doit tenir en mémoire GPU, et c'est la même définition que notre cœur. La tour Vision est à part pour tous (fichier `mmproj`
  chez les GGUF, 0,28 Go chez nous) et n'entre dans aucune taille du classement.
* **Provenance.** Chaque GGUF a été téléchargé sans jeton, à une révision figée, et son SHA-256 comparé à celui du Hub
  (`results/gguf_<nom>.json`, champ `files`). Les fichiers ont été supprimés du pod après la mesure.

## 6. Limites

* **Ce n'est pas une mesure « moteur contre moteur ».** Les GGUF sont évalués avec leurs poids exacts, mais dans le graphe PyTorch, pas
  dans llama.cpp. Les écarts numériques propres à llama.cpp ne sont pas mesurés ; ils peuvent jouer dans les deux sens. Aucun runtime ne
  lit encore le paquet LUMEN : une comparaison de vitesse ou de mémoire réelle n'est pas possible aujourd'hui.
* **Arrondi en BF16.** Les poids déquantifiés (FP32) sont arrondis en BF16 pour passer dans le même graphe que le professeur et que
  LUMEN. L'erreur relative ajoutée est d'environ 0,1 %, très en dessous de l'erreur de quantification, sauf pour les quelques tenseurs
  en Q8_0 où elle est du même ordre. Ce léger handicap est du côté des GGUF.
* **Fond agentique.** Le BF16 comparé à lui-même (autre découpage en lots) donne déjà une KL agentique de 0,55 sur tous les jetons : une
  part de la KL agentique de chaque modèle est ce bruit, commun à tous. Les jetons écrits par le modèle n'ont pas ce fond (0,015).
* **Appels d'outil.** 246 tâches : l'intervalle de confiance est d'environ ± 6 points ; ce contrôle ne départage pas des modèles
  proches.
* **Contexte.** Les fenêtres font au plus 12 288 jetons.
* **Quatre GGUF seulement**, choisis avec l'opérateur. Aucun GGUF plus gros que 17,2 Go de cœur n'a été mesuré : la taille à laquelle
  un GGUF rejoint Formic V2 n'est connue que par encadrement (§ 2).

## 7. Budget et état du pod

* Dernière ligne du journal (2026-12-05T10:22:21+00:00) : 14 h 30 de pod, ~39,5 $ dépensés sur 50 $ déclarés (40 $ au départ, 10 $ ajoutés par l'opérateur le 5 décembre à 08:55 UTC), ~10,6 $ restants (estimé : heures × 2,72 $).
* Cette suite a coûté environ 1 h 35 de pod : 30 min pour le paquet (passe, mesures, relecture, table PLE, MTP, Vision), 51 min pour les quatre GGUF (12 à 16 min chacun, appels d'outil compris), le reste en préparation et en rédaction pendant que le GPU travaillait.
* Les quatre GGUF ont été supprimés du pod après leur mesure (`results/gguf_<nom>.json` garde la provenance et les SHA-256).
* La file GPU est vide. **Le pod n'est plus utile que pour télécharger le paquet** (`/workspace/export/formic_v2_coeur14go/`, 24,5 Go), qui disparaît à l'arrêt.
