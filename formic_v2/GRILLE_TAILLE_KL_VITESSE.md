# Formic V2 — Grille de décision : taille → KL → vitesse par machine

**5 décembre 2026 — pod RunPod, 1 × RTX PRO 6000 Blackwell 96 Go.** Livrable 4 du mandat `PROMPT_AGENT_FORMIC_V2_QWEN4.md` (§ 7 et § 8).
Recette : `RECETTE_LUMEN_FORMIC_V2.md`. Rapport : `RAPPORT_FORMIC_V2_PHASE1.md`. Preuves : `results/` (`variant_R*.json`,
`pq_dev_R*.json`, `confirmation_*.json`, `toolcalls_R*.json`, `ple_courbe.json`, `mtp_acceptance*.json`, `vitesse.json`).
**La décision de la taille cible revient à l'opérateur.**

> Vocabulaire : **mesuré** (cette campagne), **publié** (par un tiers, non reproduit), **estimé** (calcul de ma part), **non testé**.
> Les KL sont **mesurées**. Tout ce qui concerne la mémoire des machines et la vitesse est **estimé** : aucun runtime n'existe pour
> Qwen4. KL et accord top-1 ne sont pas des pourcentages de capacités. Les tailles de paquet sont en Go décimaux (10⁹ octets) ; la
> mémoire des machines est en Gio (une carte « 12 Go » a 12,88 Go).

## 1. Réponse courte

La recette est la même à toutes les tailles ; seule la taille du cœur en VRAM change. Chaque ligne de la grille est un vrai paquet,
produit par une passe complète, relu depuis ses fichiers (0 différence avec les poids évalués), puis supprimé (manifeste conservé).

**Vos trois machines :**

| Votre machine | Option conseillée | KL agentique | KL des jetons écrits | KL globale | Le cœur tient-il en entier ? (estimé) | Vitesse estimée, sans MTP → avec MTP |
|---|---|---:|---:|---:|---|---|
| **RTX 3090 24 Go** | cœur **21 Go** ; table PLE à 4 bits en RAM ; paquet 31,5 Go | 0,619 | 0,0144 | 0,122 | oui, 2,7 Go de marge avec 32 k jetons de contexte | ~56 → ~70 jetons/s |
| | variante : cœur 23 Go ; paquet 33,5 Go | 0,604 | 0,0127 | 0,116 | oui, 0,7 Go de marge à 32 k | ~55 → ~69 |
| **Carte de 12 Go** (RTX 3060, 4070, 5070) | cœur **11 Go** ; table PLE à 4 bits (ou 3) en RAM ; paquet 21,5 Go (19,0) | 0,955 | 0,0536 | 0,296 | oui jusqu'à ~23 k jetons de contexte (0,4 Go de marge à 4 k) | ~51 → ~64 (RTX 3060) ; ~57 → ~70 (RTX 5070) |
| | repli : cœur 10 Go ; paquet 20,5 Go | 1,071 | 0,0663 | 0,361 | oui, 0,8 Go de marge à 32 k | ~51 → ~64 (RTX 3060) |
| **MacBook Air M3 24 Go** | cœur **15 Go** ; table PLE sur SSD ; paquet 25,5 Go | 0,738 | 0,0260 | 0,177 | oui, 0,6 Go de marge à 32 k | ~14 → ~18 jetons/s |
| | repli : cœur 14 Go ; paquet 24,5 Go | 0,774 | 0,0319 | 0,196 | oui, 1,6 Go de marge à 32 k | ~14 → ~18 |
| Carte de 8 Go (RTX 3060 Ti) | aucun cœur fidèle ne tient en entier ; piste **non testée** : cœur de 10 Go en mode hybride (§ 5) | 1,071 | 0,0663 | 0,361 | non : 67 % des experts en VRAM, les autres en RAM | ~42 [28 ; 47] sans MTP |
| *Repère : le BF16 contre lui-même (bruit numérique)* | — | *~0,55* | *0,015* | *~0,08 à 0,11* | — | — |

J'ai compris « 3060 Ti 12 Go » comme la classe des cartes de 12 Go (la RTX 3060 Ti existe en 8 Go, la RTX 3060 en 12 Go) ; les deux
cas sont dans le tableau. KL : sélection P-Q dev.

**Trois faits pour décider :**

1. **À 21 Go, le modèle quantifié est au niveau du bruit numérique du professeur** sur ce que le modèle écrit (KL 0,0144 ; le BF16
   comparé à lui-même avec une autre taille de lot donne 0,015). Passer à 23 Go ne change plus la KL globale que de −5 %. La 3090 peut recevoir un Formic V2 pratiquement
   indiscernable du BF16 dans ce graphe.
2. **Entre 10 et 15 Go, chaque Go compte ; sous 10 Go, le modèle se défait.** De 10 à 15 Go, la KL des jetons écrits est divisée par
   2,5 et la KL globale par 2,0. À 6,3 Go, la KL globale est de 1,028, le top-1 de 63,6 % et 10,6 % seulement des appels d'outil
   sont valides : il n'y a pas de paquet fidèle qui tienne en entier sur une carte de 8 Go.
3. **La vitesse dépend peu de la taille** tant que le cœur tient en VRAM (**estimé**). D'après l'étalonnage sur Formic V1 et V1.5, Qwen4
   est limité par le nombre de matrices appliquées par jeton (~1 280), pas par les octets lus : sur la 3090, ~60 jetons/s à 10 Go
   et ~56 à 21 Go. Sur chaque machine, le bon choix est donc **le plus gros cœur qui tient**. Sans spéculation MTP, Formic V2
   serait un peu plus lent que V1.5 ; avec le MTP (82,4 à 85,9 % des jetons proposés acceptés entre 11 et 18 Go, **mesuré**), il passe devant.

**Recommandation** (détail au § 7) :

Produire **trois paquets** avec la même recette : **11 Go** (cartes de 12 Go), **15 Go** (MacBook Air M3 24 Go et cartes de 16 Go)
et **21 Go** (RTX 3090). Ne pas produire de paquet de 6 à 7 Go pour les cartes de 8 Go. Les tailles exactes peuvent être ajustées au
dixième de Go quand la mémoire réelle du runtime sera connue : un paquet se refait en ~25 min de GPU avec ce code.

## 2. La grille (format du mandat § 8)

KL mesurées sur la sélection P-Q dev (150 fenêtres, dont 66 agentiques ; IC à 95 % par bootstrap des fenêtres). Colonnes des machines :
**estimé** ; « tient » = le cœur entier, le cache et l'état tiennent en mémoire GPU avec 32 k jetons de contexte ; vitesse centrale sans
spéculation MTP → avec spéculation MTP.

| Cœur en VRAM | Table PLE (débit, taille, où) | Paquet complet | **KL agentique** [IC 95 %] | KL jetons écrits | KL réponses d'outil | KL globale [IC 95 %] | Appels valides (BF16 56,9 %) | 12 Go (RTX 3060, 4070, 5070) | 16 Go (RTX 4060 Ti, 5060 Ti) | RTX 3090 24 Go | MacBook Air M3 24 Go | RTX 3060 Ti 8 Go |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **6,30 Go** (non viable) | 4 bits, 10,24 Go, RAM (SSD sur Mac) | 16,82 Go | **1,890** [1,780 ; 1,992] | 0,2650 | 2,115 | 1,028 [0,971 ; 1,091] | 10,6 % | tient ; ~54 à 59 → 63 à 67 j/s | tient ; ~52 à 56 → 61 à 65 j/s | tient ; ~61 → 69 j/s | tient ; ~16 → 19 j/s | tient ; ~56 → 65 j/s |
| **10,00 Go** | 4 bits, 10,24 Go, RAM (SSD sur Mac) | 20,52 Go | **1,071** [0,993 ; 1,142] | 0,0663 | 1,300 | 0,361 [0,341 ; 0,385] | 54,9 % | tient ; ~51 à 57 → 64 à 70 j/s | tient ; ~49 à 54 → 61 à 66 j/s | tient ; ~60 → 72 j/s | tient ; ~15 → 19 j/s | **ne tient pas** (−2,9 Go) |
| **11,03 Go** | 4 bits, 10,24 Go, RAM (SSD sur Mac) | 21,54 Go | **0,955** [0,882 ; 1,021] | 0,0536 | 1,170 | 0,296 [0,278 ; 0,317] | 57,7 % | tient jusqu'à ~23 k jetons ; ~51 à 57 → 64 à 70 j/s | tient ; ~48 à 53 → 61 à 66 j/s | tient ; ~59 → 72 j/s | tient ; ~15 → 19 j/s | **ne tient pas** (−3,9 Go) |
| **14,00 Go** | 4 bits, 10,24 Go, RAM (SSD sur Mac) | 24,52 Go | **0,774** [0,708 ; 0,834] | 0,0319 | 0,966 | 0,196 [0,184 ; 0,210] | 59,8 % | **ne tient pas** (−2,6 Go) | tient ; ~45 à 51 → 59 à 65 j/s | tient ; ~58 → 72 j/s | tient ; ~14 → 18 j/s | **ne tient pas** (−6,9 Go) |
| **15,00 Go** | 4 bits, 10,24 Go, RAM (SSD sur Mac) | 25,52 Go | **0,738** [0,673 ; 0,796] | 0,0260 | 0,927 | 0,177 [0,165 ; 0,190] | 58,1 % | **ne tient pas** (−3,6 Go) | tient ; ~45 à 51 → 58 à 64 j/s | tient ; ~58 → 71 j/s | tient ; ~14 → 18 j/s | **ne tient pas** (−7,9 Go) |
| **18,00 Go** | 4 bits, 10,24 Go, RAM (SSD sur Mac) | 28,52 Go | **0,660** [0,598 ; 0,713] | 0,0181 | 0,835 | 0,140 [0,130 ; 0,150] | 56,1 % | **ne tient pas** (−6,6 Go) | **ne tient pas** (−2,3 Go) | tient ; ~57 → 71 j/s | **ne tient pas** (−1,8 Go) | **ne tient pas** (−10,9 Go) |
| **21,00 Go** | 4 bits, 10,24 Go, RAM (SSD sur Mac) | 31,52 Go | **0,619** [0,560 ; 0,671] | 0,0144 | 0,784 | 0,122 [0,113 ; 0,132] | 59,3 % | **ne tient pas** (−9,6 Go) | **ne tient pas** (−5,3 Go) | tient ; ~56 → 70 j/s | **ne tient pas** (−4,8 Go) | **ne tient pas** (−13,9 Go) |
| **22,99 Go** | 4 bits, 10,24 Go, RAM (SSD sur Mac) | 33,51 Go | **0,604** [0,545 ; 0,656] | 0,0127 | 0,765 | 0,116 [0,107 ; 0,126] | 58,9 % | **ne tient pas** (−11,6 Go) | **ne tient pas** (−7,3 Go) | tient ; ~55 → 69 j/s | **ne tient pas** (−6,8 Go) | **ne tient pas** (−15,9 Go) |

* **Cœur en VRAM** = fichiers FE8 réels des matrices E8 du texte + petits tenseurs en BF16 + bloc MTP (429 Mo). Table PLE et Vision à part.
* **Paquet complet** = cœur + table PLE à 4 bits (10,24 Go réels) + Vision à 5 bpw (0,28 Go). Avec la table à 3 bits : −2,56 Go.
* **Appels valides** : 246 tâches d'appel d'outil à un tour, en glouton ; part des tâches où l'appel se parse, vise les fonctions
  attendues et porte les arguments attendus. Le BF16 lui-même obtient 56,9 % : les arguments de référence du jeu ne sont pas toujours
  ceux que Qwen4 choisit. Les écarts de 2 à 3 points entre tailles sont dans le bruit de ce contrôle (246 tâches).
* **Repère du bruit numérique** (professeur contre lui-même avec une autre taille de lot, § 4 du rapport) : KL agentique ~0,55, qui est un
  fond qu'aucune quantification ne franchit ; jetons écrits 0,015 ; KL globale ~0,08 à 0,11 (estimé).

## 3. Détail des KL — mesuré

Sélection (dev) et confirmation (conf, 154 fenêtres dont 70 agentiques, scellée pendant toute la mise au point de la recette ; lue une
fois pour T0 et la taille de référence au gel, une fois pour les autres tailles à la fin de la grille).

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

Agentique par segment (KL, sélection). « Écrits » = ce que le modèle génère (texte, raisonnement, appels d'outil) ; « lus » = le reste.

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

Appels d'outil :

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
  d'outil qui se parsent encore.
* **De 10 à 15 Go, la pente est forte.** KL des jetons écrits 0,0663 → 0,0260 (÷ 2,5) ; KL globale 0,361 → 0,177
  (÷ 2,0). Un Go de plus vaut −18 % de KL globale entre 10 et 11 Go, encore −10 % entre 14 et 15 Go.
* **De 15 à 21 Go, le gain continue en ralentissant** : KL globale 0,177 → 0,140 → 0,122 ; les jetons écrits passent sous
  le bruit numérique du professeur (0,015) à 21 Go (0,0144).
* **Au-delà** : à 23 Go, 0,0127 sur les jetons écrits et 0,116 de KL globale, soit −5 % pour 2 Go de plus.
* **La KL agentique tout jeton** descend de 1,071 (10 Go) à 0,604 (23 Go) et bute sur le fond du professeur (~0,55). Elle est
  portée par les jetons lus (réponses d'outil 1,300 → 0,765), que le modèle ne génère jamais.
* **Le format des appels d'outil tient dès 10 Go** ; la part des appels identiques à ceux du BF16 monte de 60,2 % (10 Go) à
  70,7 % (23 Go).
* **La confirmation reproduit la sélection** : même classement, même pente (KL globale de la confirmation rapportée à celle de la
  sélection : de +1,8 % à 10 Go à +5,2 % à 21 Go).

## 4. La table PLE (20,48 Mds de poids, hors VRAM) — mesuré

Cœur de 11,03 Go fixé, sélection P-Q dev. Chaque débit a été écrit en fichiers FE8 réels (128 fragments) ; trois fragments relus.

| Débit de la table PLE | Octets réels | KL agentique | Jetons écrits | Jetons lus | KL globale | Code | Relecture de 3 fragments |
|---|---:|---:|---:|---:|---:|---:|---|
| 2 bits (2,00 bpw réels) | 5,12 Go | 0,997 | 0,0553 | 1,181 | 0,315 | 0,190 | 0 différence |
| 3 bits (3,00 bpw réels) | 7,68 Go | 0,963 | 0,0543 | 1,139 | 0,299 | 0,149 | 0 différence |
| 4 bits (4,00 bpw réels) | 10,24 Go | 0,955 | 0,0536 | 1,131 | 0,296 | 0,142 | 0 différence |
| 6 bits (6,00 bpw réels) | 15,36 Go | 0,950 | 0,0544 | 1,124 | 0,295 | 0,140 | 0 différence |
| 8 bits (7,46 bpw réels) | 19,09 Go | 0,948 | 0,0527 | 1,123 | 0,296 | 0,139 | 0 différence |
| BF16 (table du professeur) | 40,96 Go | 0,953 | 0,0543 | 1,128 | 0,295 | 0,139 | — |

* **À partir de 4 bits, la table quantifiée vaut la table BF16** (écarts dans le bruit). Débit par défaut : 4 bits, 10,24 Go.
* **3 bits (7,68 Go)** : +0,8 % de KL agentique, +1,0 % de KL globale, +5 % sur le code. Bon choix quand la RAM est comptée.
* **2 bits (5,12 Go)** : +4,4 % et +6,4 % ; le code en souffre le plus (+34 %).
* Un seul pas pour toute la table (toutes les lignes utiles ont la même norme) ; quantification sans rétroaction.
* La table ne pèse ni dans la VRAM ni dans la vitesse : 16 lignes de 128 poids par jeton, soit 1 Ko à 4 bits.
* **Où la mettre.** Sur un PC : en RAM (il faut 10,24 Go libres à 4 bits, 7,68 Go à 3 bits) ou sur SSD. Sur un Mac, la mémoire est
  partagée avec le cœur : sur SSD. La lecture sur SSD est légère (16 petites lectures par jeton généré, **estimé**), mais le format FE8
  est un codage entropique par fragment, sans accès direct : le runtime devra ranger la table par blocs indexés (par exemple 64 lignes
  par bloc de ~4 Ko, avec une table d'adresses de ~13 Mo). **Non réalisé ici.**

## 5. Ce qui tient sur chaque machine — estimé

Mémoire hors poids retenue (`jobs/050_vitesse.py`) : 0,8 Go d'exécution (contexte CUDA ou Metal, tampons, logits ; hypothèse) ; état
récurrent des couches DeltaNet : 63 Mo, **indépendant de la longueur du contexte** ; cache clé-valeur des 10 couches QSA et clés de
l'indexeur : 21,1 Ko par jeton de contexte (0,09 Go à 4 k jetons, 0,69 Go à 32 k) ; 0,5 Go réservés à l'affichage sur une carte de
bureau (hypothèse) ; sur un Mac, 2/3 de la mémoire unifiée utilisables par le GPU (limite par défaut de Metal, publié, à vérifier ;
réglable).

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

* **Ces seuils ont une incertitude de quelques centaines de Mo** (mémoire d'exécution du futur runtime, autres applications ouvertes).
  Une taille dont la marge est inférieure à ~0,5 Go est à valider sur la machine avant d'être figée.
* **Correction du 5 décembre, 04:20 UTC** : la première version de ce tableau comptait la mémoire des cartes en Go décimaux. Les seuils
  annoncés avant cette heure (10,55 / 14,55 / 21,95 Go) étaient trop prudents de 0,6 à 1,8 Go.
* **Si le cœur ne tient pas en entier**, les experts qui débordent en RAM sont lus par le PCIe. Le mandat cite un cas où la vitesse
  s'effondre (V1.5 en hybride sur une RTX 2050 : ~6 jetons/s, chiffre de l'opérateur) : plus de la moitié du modèle y était hors
  d'une carte de portable. Pour un cœur qui dépasse la VRAM de 20 à 40 %, l'estimation ci-dessous est moins sévère.

**Mode hybride — estimé, non testé.** Hypothèses : les matrices lues en entier à chaque jeton restent en VRAM ; `embed` passe en RAM ;
les experts les plus sollicités remplissent la VRAM restante ; les autres restent en RAM et sont envoyés à la carte quand le routeur
les appelle. La part des activations qui tombent hors VRAM est **mesurée** sur la calibration (comptes de routage de chaque passe :
le routage est assez étalé, la moitié la plus sollicitée des experts reçoit ~75 % des activations). Le débit du lien et le surcoût
par transfert sont des **hypothèses non étalonnées** : 3 / 8 / 16 Go/s et 60 / 30 / 15 µs (pessimiste / central / optimiste).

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

Lecture : un cœur un cran au-dessus de ce qui tient perdrait de l'ordre de 10 à 25 % de vitesse pour un gain de fidélité net. **C'est
la seule voie pour les cartes de 8 Gio** (aucun cœur fidèle n'y tient en entier, voir la ligne 6,30 Go de la grille). Rien de cela
n'est mesuré : à valider dans le runtime avant d'y compter.

* `embed` (0,15 à 0,4 Go selon la taille) n'est lu qu'une ligne par jeton : le runtime peut le laisser en RAM pour gagner autant de VRAM.
* Le bloc MTP (0,43 Go) est compté dans le cœur.

## 6. Vitesse — estimé, à étalonner sur le runtime

**Formule.** Temps d'une passe du modèle principal = octets lus / (bande passante × rendement) + lancements × temps par lancement.

* **Octets lus par jeton** : les 8 experts routés de chaque couche (1,007 Md de poids), plus tout ce qui est lu en entier à chaque
  jeton : DeltaNet (1,007 Md), tête (0,509), connexions hyper (0,340), QSA (0,273), expert partagé (0,126), petits tenseurs en BF16
  (0,063), chacun à son débit réel.
* **Lancements par jeton** : une matrice appliquée = un lancement ; **1 276 par jeton** (716 si le runtime regroupe les 8 experts
  d'une couche en un lancement par matrice).
* **Étalonnage** sur les deux points fournis par l'opérateur pour chaque machine (Formic V1 dense : 64 et 9,6 jetons/s ; Formic V1.5
  MoE : 68 et 17 jetons/s) : deux équations, deux inconnues. RTX 3090 : rendement 0,99, 11,8 µs par lancement ; MacBook Air M3 : rendement 1,07, 40,1 µs par lancement. Hypothèses (**estimées** d'après les rapports du dépôt,
  `formic_runtime/` n'étant pas dans cette branche) : V1 lit 8,99 Go et applique ~500 matrices par jeton ; V1.5 lit 1,57 Go et en
  applique ~1 100. Les cartes NVIDIA sans mesure reprennent les constantes de la 3090 avec leur bande passante publiée.
* **Qwen4 ressemble à V1.5, en plus marqué** : beaucoup de petites matrices. Sur la 3090, 80 à 90 % du temps d'une passe est fait de
  lancements. C'est pourquoi la vitesse dépend si peu de la taille, et pourquoi le regroupement des experts dans le runtime compte
  plus que le débit.
* **Spéculation MTP** (acceptation **mesurée** en Python avec `generate(use_mtp=True)` de Transformers, 40 invites, 96 jetons gloutons) :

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

  Une passe avec MTP traite 2 jetons (matrices denses lues une fois, experts des deux jetons, couche MTP en plus) et produit 1 + a
  jetons, a = taux d'acceptation de l'élève (interpolé en taille entre les élèves mesurés). Gain estimé : environ +20 à +25 % à partir
  de 10 Go de cœur. Le MTP supporte la quantification : 86,9 % à 4 bpw contre 87,1 % en BF16.
* **Intervalle** : pessimiste = temps par lancement × 1,3, sans MTP ; central = constantes étalonnées, sans MTP ; « MTP » = central
  avec spéculation ; optimiste = experts regroupés et spéculation.

Jetons par seconde : central [pessimiste ; optimiste], puis central avec MTP.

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

**Comparaison avec les versions précédentes** (jetons/s ; V1 et V1.5 : chiffres de l'opérateur ; V2 : estimé) :

| Machine | Formic V1 (dense 27B, 9,97 Go) | Formic V1.5 (MoE, 8,86 Go) | Formic V2 : cœur | sans MTP [pessimiste] | avec MTP | optimiste (experts regroupés et MTP) |
|---|---:|---:|---|---:|---:|---:|
| RTX 3090 24 Go | 64 | 68 | 21 Go | ~56 [45] | ~70 | ~139 |
| | | | 11 Go | ~59 [47] | ~72 | ~152 |
| MacBook Air M3 24 Go | 9,6 | 17 | 15 Go | ~14 [12] | ~18 | ~32 |
| RTX 3060 Ti 8 Go | 27 | — | 10 Go en mode hybride (non testé) | ~42 [28] | — | — |
| RTX 3060 12 Go | — | — | 11 Go | ~51 [41] | ~64 | ~118 |

Sans spéculation ni regroupement des experts, **Formic V2 ne ferait pas mieux que V1.5** sur la 3090 et sur le M3 ; avec le MTP il est
au niveau ou légèrement devant ; le regroupement des experts est ce qui donnerait un vrai écart. Ces colonnes dépendent du runtime,
pas de la quantification.

Les KL publiées de V1 (0,1015 sur les 600 documents du protocole Formic, `formic_v7/RAPPORT_V7.md`) et de V1.5 (0,0584 sur P-I2, dont
0,232 en agentique, `formic_inkling/RAPPORT_INKLING_F1.md`) portent sur d'autres modèles et d'autres protocoles : elles ne se comparent
pas aux KL de cette grille. À débit comparable (~2,4 bpw), Qwen4 perd nettement plus (KL hors agentique ~0,20 à 11 Go) : tout indique un
modèle plus sensible à la quantification, sans que la comparaison soit rigoureuse.

**Repère publié** (Unsloth, GGUF, tailles **avec** la table PLE, non reproduit, protocole de KL inconnu) : UD-IQ2_XXS 23,4 Go,
UD-Q2_K_XL 27,7 Go, UD-IQ3_XXS 28,7 Go, UD-IQ4_XS 32,0 Go, UD-Q4_K_XL 36,2 Go. Aucun GGUF n'a été téléchargé ni mesuré : il faut
l'accord de l'opérateur et un chargeur à écrire.

## 7. Recommandation

**1. Cœur de 21 Go — RTX 3090 24 Go.** KL des jetons écrits au niveau du bruit du professeur (0,0144), KL globale 0,122, top-1 85,5 %, 69,5 %
d'appels d'outil identiques à ceux du BF16. 2,7 Go de marge avec 32 k jetons de contexte. Vitesse estimée ~56 jetons/s, ~70 avec
MTP : à peine moins qu'un petit cœur (~59 à 11 Go). Le cœur de 23 Go tient aussi, avec 0,7 Go de marge seulement à 32 k jetons,
pour −2 % de KL agentique et −5 % de KL globale. Si la KL passe avant tout et que la mémoire réelle du runtime le confirme,
c'est l'option la plus fidèle ; sinon 21 Go garde de la marge pour un gain que les jetons écrits ne voient déjà plus.

**2. Cœur de 15 Go — MacBook Air M3 24 Go et cartes de 16 Go.** KL agentique 0,738, jetons écrits 0,0260, KL globale 0,177,
top-1 82,9 %. Sur le Mac, la table PLE va sur SSD (le cœur et la table ne tiennent pas ensemble dans 24 Gio) ; marge de 0,6 Go à
32 k jetons, si macOS laisse bien 16 Gio au GPU. Sur une carte de 16 Go : 0,7 Go de marge à 4 k jetons, 0,1 Go à 32 k. C'est
juste : si le runtime consomme plus que prévu, prendre 14 Go (0,774 / 0,0319 / 0,196 ; 1,1 Go de marge à 32 k). Vitesse estimée :
~14 → ~18 jetons/s sur le M3, ~45 → ~58 sur une RTX 4060 Ti 16 Go, ~51 → ~64 sur une RTX 5060 Ti 16 Go.

**3. Cœur de 11 Go — cartes de 12 Go.** C'est la taille sur laquelle la recette a été mise au point, gelée et confirmée : KL agentique
0,955, jetons écrits 0,0536, KL globale 0,296, top-1 78,5 %, appels d'outil valides au niveau du BF16. Elle tient jusqu'à ~23 k
jetons de contexte (0,4 Go de marge à 4 k). Pour 32 k jetons ou davantage de marge : 10 Go (1,071 / 0,0663 / 0,361), au prix de
+22 % de KL globale pour 1 Go de moins. Vitesse estimée ~51 → ~64 jetons/s (RTX 3060), ~57 → ~70 (RTX 5070).

**4. Cartes de 8 Go et Mac de 16 Go.** Aucun cœur fidèle ne tient en entier sur 8 Go : ne pas produire de paquet de 6 à 7 Go. Si ces
cartes comptent, la piste est le cœur de 10 ou 11 Go en mode hybride (§ 5), estimé à ~42 jetons/s sur une RTX 3060 Ti (27 avec
V1) : à valider dans le runtime avant d'y compter. Un Mac de 16 Go reçoit le cœur de 10 Go jusqu'à ~27 k jetons de contexte,
table PLE sur SSD (~16 → ~20 jetons/s estimés).

**Dans tous les cas** : table PLE à 4 bits (3 bits quand la RAM est comptée) ; bloc MTP à 4 bpw et spéculation dans le runtime ;
regroupement des 8 experts d'une couche. Ces deux derniers points pèsent plus sur la vitesse que le choix de la taille.

**Ce choix revient à l'opérateur.** La production des paquets finaux et le portage du runtime relèvent du mandat suivant.

## 8. Ce qui n'a pas été mesuré

* **Aucune vitesse** : le § 6 est un modèle étalonné sur deux points de deux autres modèles ; le rendement et le temps par lancement
  du futur runtime Qwen4 sont inconnus, comme le coût réel d'une passe à 2 jetons.
* **La mémoire réelle** d'un runtime sur chaque machine (§ 5) : les seuils sont des estimations.
* **Aucune tâche d'agent de bout en bout** ; les « appels valides » sont un contrôle de format sur des tâches à un tour.
* **Contexte au-delà de 12 288 jetons** (limite mémoire du graphe de référence sur ce pod) ; l'indexeur QSA reste en BF16.
* **Concurrents** : aucun GGUF Unsloth mesuré sur ce protocole.
* **Table PLE sur SSD** et son format à accès direct ; `embed` en RAM.
* **Tailles intermédiaires** : à interpoler entre deux lignes voisines de la grille.
* **Vision** au-delà de 8 images synthétiques (tour à 5 bpw : KL 0,289 contre 0,281 avec la tour BF16, élève de 11,03 Go).
* **Une seule graine** ; les intervalles ne couvrent que le tirage des fenêtres.
