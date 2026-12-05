## 2. BFCL v4, catégories à un tour (mesuré)

| Groupe | Questions | BF16 (origine) | Formic V2, cœur 14 Go | Écart en points (IC 95 %) | Questions gagnées / perdues | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| **Toutes les questions** | 3641 | 73,8 % | 74,4 % | +0,5 [−0,8 ; +1,9] | 328 / 308 | 0,451 |
| Questions où un appel est attendu | 2501 | 72,9 % | 72,8 % | −0,1 [−1,8 ; +1,6] | 233 / 235 | 0,963 |
| Jeu d'origine (non « live ») | 1390 | 74,4 % | 75,9 % | +1,5 [−0,6 ; +3,7] | 134 / 113 | 0,203 |
| Jeu « live » (apporté par les utilisateurs) | 2251 | 73,5 % | 73,4 % | −0,0 [−1,7 ; +1,7] | 194 / 195 | 1,000 |
| Questions pièges (aucun appel attendu) | 1124 | 76,0 % | 78,1 % | +2,1 [−0,1 ; +4,4] | 94 / 70 | 0,072 |

Par catégorie :

| Catégorie | Questions | BF16 (origine) | Formic V2, cœur 14 Go | Écart en points (IC 95 %) |
|---|---:|---:|---:|---:|
| `simple_python` | 400 | 90,8 % | 87,2 % | −3,5 [−7,2 ; +0,0] |
| `simple_java` | 100 | 30,0 % | 44,0 % | +14,0 [+6,0 ; +23,0] |
| `simple_javascript` | 50 | 24,0 % | 26,0 % | +2,0 [−10,0 ; +16,0] |
| `multiple` | 200 | 91,0 % | 91,5 % | +0,5 [−3,5 ; +4,5] |
| `parallel` | 200 | 60,5 % | 65,5 % | +5,0 [−3,5 ; +13,0] |
| `parallel_multiple` | 200 | 73,0 % | 75,0 % | +2,0 [−4,5 ; +9,0] |
| `irrelevance` | 240 | 75,0 % | 77,1 % | +2,1 [−2,5 ; +6,7] |
| `live_simple` | 258 | 72,5 % | 67,8 % | −4,7 [−9,7 ; +0,0] |
| `live_multiple` | 1053 | 72,0 % | 71,3 % | −0,7 [−3,2 ; +1,9] |
| `live_parallel` | 16 | 56,2 % | 56,2 % | +0,0 [−25,0 ; +25,0] |
| `live_parallel_multiple` | 24 | 58,3 % | 62,5 % | +4,2 [−12,5 ; +20,8] |
| `live_irrelevance` | 884 | 76,2 % | 78,4 % | +2,1 [−0,3 ; +4,6] |
| `live_relevance` | 16 | 75,0 % | 62,5 % | −12,5 [−37,5 ; +12,5] |

Agrégats calculés comme le classement BFCL (moyenne des catégories « non live », moyenne pondérée des catégories « live ») :

| Agrégat | BF16 (origine) | Formic V2, cœur 14 Go |
|---|---:|---:|
| Non-Live AST | 68,2 % | 71,1 % |
| Live AST | 71,7 % | 70,3 % |
| Irrelevance | 75,0 % | 77,1 % |
| Live irrelevance | 76,2 % | 78,4 % |
| Live relevance (16 questions) | 75,0 % | 62,5 % |

Réponses arrêtées avant la fin de leur tour (règle des 160 jetons sans appel, ou plafond de 512 jetons) : 362 pour BF16, 340 pour F14.

## 3. EvalPlus : HumanEval+ et MBPP+ (mesuré)

| Jeu de tests | Problèmes | BF16 (origine) | Formic V2, cœur 14 Go | Écart en points (IC 95 %) | Gagnés / perdus | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| HumanEval (tests d'origine) | 164 | 90,9 % | 95,1 % | +4,3 [+0,6 ; +7,9] | 9 / 2 | 0,065 |
| HumanEval+ (tests renforcés) | 164 | 86,6 % | 89,0 % | +2,4 [−1,8 ; +6,7] | 8 / 4 | 0,388 |
| MBPP (tests d'origine) | 378 | 85,4 % | 83,9 % | −1,6 [−4,5 ; +1,6] | 14 / 20 | 0,392 |
| MBPP+ (tests renforcés) | 378 | 72,5 % | 71,4 % | −1,1 [−3,7 ; +1,6] | 12 / 16 | 0,572 |
| Les deux, tests d'origine | 542 | 87,1 % | 87,3 % | +0,2 [−2,2 ; +2,6] | 23 / 22 | 1,000 |
| **Les deux, tests renforcés** | 542 | 76,8 % | 76,8 % | +0,0 [−2,2 ; +2,2] | 20 / 20 | 1,000 |

Réponses dont le bloc de code n'était pas fermé à 512 jetons (comptées telles quelles) : 39 sur 542 pour BF16, 37 sur 542 pour F14.

