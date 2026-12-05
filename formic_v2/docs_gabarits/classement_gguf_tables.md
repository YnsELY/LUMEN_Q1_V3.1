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
