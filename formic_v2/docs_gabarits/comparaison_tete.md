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

