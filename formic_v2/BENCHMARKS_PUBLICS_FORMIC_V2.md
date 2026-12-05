# Formic V2 — deux benchmarks publics, face au BF16 (BFCL v4 et EvalPlus)

5 décembre 2026, sur instruction de l'opérateur : passer le paquet final (cœur de 14 Go, identifiant F14) sur des benchmarks
publics connus, à côté du modèle d'origine en BF16, dans le temps restant du pod. Tous les nombres sont **mesurés** sur le pod.

## 1. Réponse courte

**Formic V2 (cœur de 14 Go) obtient les mêmes scores que le BF16 sur les deux benchmarks.** Sur les totaux, aucun écart ne sort de
l'intervalle de confiance, ni sur les appels de fonction, ni sur le code.

| Benchmark | Questions | BF16 (origine) | Formic V2, cœur 14 Go | Écart en points (IC 95 %) |
|---|---:|---:|---:|---:|
| **BFCL v4**, appels de fonction, un tour | 3 641 | 73,8 % | 74,4 % | +0,5 [−0,8 ; +1,9] |
| BFCL v4, questions où un appel est attendu | 2 501 | 72,9 % | 72,8 % | −0,1 [−1,8 ; +1,6] |
| **HumanEval+ et MBPP+** (EvalPlus, tests renforcés) | 542 | 76,8 % | 76,8 % | 0,0 [−2,2 ; +2,2] |
| HumanEval+ seul | 164 | 86,6 % | 89,0 % | +2,4 [−1,8 ; +6,7] |
| MBPP+ seul | 378 | 72,5 % | 71,4 % | −1,1 [−3,7 ; +1,6] |

* **Ce que la mesure permet de dire.** Sur BFCL, une baisse de plus de 0,8 point est exclue à 95 % ; sur EvalPlus, une baisse de
  plus de 2,2 points. Une différence plus petite que cela, dans un sens ou dans l'autre, ne serait pas vue.
* **Les réponses changent, le taux de réussite non.** Sur BFCL, 636 questions sur 3 641 (17 %) basculent : 328 gagnées par Formic V2,
  308 perdues. Sur EvalPlus, 40 problèmes sur 542 basculent : 20 gagnés, 20 perdus. La quantification déplace donc des réponses
  proches de la limite, sans faire baisser le taux de réussite.
* **Par catégorie, les écarts vont dans les deux sens** (§ 2). Un seul sort nettement : `simple_java`, +14 points en faveur de
  Formic V2 (100 questions, [+6 ; +23]). Deux touchent la limite dans l'autre sens : `simple_python` −3,5 [−7,2 ; 0,0] et
  `live_simple` −4,7 [−9,7 ; 0,0]. Avec treize catégories, un ou deux écarts de cette taille sont attendus par hasard ; ils ne
  disent pas que Formic V2 est meilleur ou moins bon que l'original sur un type de question.
* **C'est bien le paquet livré qui a été mesuré.** Les poids ont été relus depuis `coeur.tar` ; le modèle rechargé redonne
  exactement les 246 sorties d'appel d'outil enregistrées pour F14 (246 sur 246).
* **Ce ne sont pas les scores des classements publics** (réflexion désactivée, adaptateur Qwen4 maison pour BFCL, voir § 4 et § 5).
  Le nombre utile est l'écart entre les deux modèles, passés à l'identique.
* **Vitesse sur le pod** (`results/vitesse_pod.json`) : 19,9 jetons/s pour une génération, 265 jetons/s au total pour 32 en
  parallèle. C'est la vitesse du graphe PyTorch avec des poids BF16, la même pour les deux modèles, pas celle d'un moteur Formic.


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


## 4. Méthode

* **Les deux modèles passent exactement les mêmes questions, dans le même graphe.** Graphe PyTorch de Transformers 5.26.0, poids en
  BF16, génération gloutonne (température 0), réflexion désactivée (`reasoning_effort="off"` dans le gabarit officiel de Qwen4), mêmes
  lots dans le même ordre. Le BF16 est le checkpoint `Qwen/Qwen4-35B-A3B`. Formic V2 est le paquet final F14 : ses poids ont été
  **relus depuis `coeur.tar`**, l'archive livrée, puis la table PLE à 4 bits a été installée (`lab/q4_load_pkg.py`,
  `jobs/143_bench_F14.py`). Contrôle avant de générer : les 246 tâches d'appel d'outil de la campagne sont rejouées et comparées aux
  sorties enregistrées pour F14 (`results/bench_chargement_F14.json`).
* **BFCL v4** (Berkeley Function Calling Leaderboard, dépôt `ShishirPatil/gorilla`, révision `6ea57973`). Les 13 catégories à un
  tour, 3 641 questions : jeu d'origine (Python, Java, JavaScript, appels multiples, parallèles, questions pièges) et jeu « live ».
  Viennent du dépôt officiel : les questions, les réponses attendues, le prétraitement des descriptions de fonctions et le
  vérificateur AST, importé tel quel. Les catégories à plusieurs tours, mémoire et recherche web ne sont pas passées : elles demandent
  des environnements simulés.
* **Ce qui est propre à cette mesure pour BFCL** (`lab/bench_bfcl.py`). Qwen4 n'a pas d'adaptateur dans BFCL. L'invite est donc le
  gabarit officiel de Qwen4 avec les fonctions passées en `tools=` ; les appels sont lus dans le balisage natif de Qwen4
  (`<function=…><parameter=…>`) ; les valeurs des paramètres non textuels sont converties par `json.loads` d'après le type déclaré.
  Une réponse qui n'a ouvert aucun appel d'outil dans ses 160 premiers jetons est arrêtée et comptée « sans appel » ; une réponse qui
  a ouvert un appel continue jusqu'à la fin de son tour, 512 jetons au plus. Cette règle d'arrêt a été ajoutée pour tenir dans le
  temps du pod ; elle est la même pour les deux modèles.
* **EvalPlus** (paquet `evalplus` 0.3.1 ; HumanEval+ v0.1.10, 164 problèmes ; MBPP+ v0.2.0, 378 problèmes). Invite d'EvalPlus pour
  les modèles de conversation, rendue par le gabarit de Qwen4 ; 512 jetons au plus (EvalPlus : 768 par défaut), arrêt à la fermeture
  du bloc de code. L'extraction du code (`evalplus.sanitize`) et l'exécution des tests (`evalplus.evaluate`) sont celles d'EvalPlus.
  Le code écrit par les modèles est exécuté sous l'utilisateur `nobody`, sans droit d'écriture hors de son dossier
  (`jobs/142_bench_note.py`).
* **Statistiques.** Chaque question vaut 0 ou 1. L'écart entre les deux modèles est donné avec un IC 95 % par bootstrap apparié
  (10 000 tirages sur les questions) et un test exact de McNemar sur les questions où les deux modèles diffèrent.

## 5. Limites

* **Ce ne sont pas les scores du classement public.** L'adaptateur Qwen4 pour BFCL est le nôtre, la réflexion est désactivée et la
  règle d'arrêt à 160 jetons est ajoutée. Le nombre utile est l'écart entre Formic V2 et le BF16, passés à l'identique ; les niveaux
  absolus ne se comparent pas à ceux d'autres modèles du classement.
* **Aucun score publié du BF16 n'existe sur ces deux benchmarks** : la fiche de Qwen4-35B-A3B publie douze autres benchmarks
  (agents, dépôts de code, GPQA, image, vidéo). Le BF16 a donc été mesuré ici, avec le même outillage.
* **Réflexion désactivée.** Avec la réflexion, les deux modèles iraient sans doute plus haut ; l'effet de la quantification sur une
  longue réflexion n'est pas mesuré ici.
* **Plafond d'EvalPlus dans cet environnement.** Les solutions de référence d'EvalPlus, passées par la même chaîne, obtiennent
  97,6 % sur HumanEval+ et 98,4 % sur MBPP+ au lieu de 100 % : quelques tests dépassent le temps limite sur ce pod. Ce plafond est
  le même pour les deux modèles. Pour la même raison, la notation n'est pas exactement répétable : rejouée deux fois sur les mêmes
  réponses du BF16, elle a donné 86,0 % puis 86,6 % sur HumanEval+ (un problème d'écart).
* **Réponses de code coupées.** 39 réponses du BF16 et 37 de Formic V2, sur 542, n'avaient pas fermé leur bloc de code à 512 jetons ;
  elles sont notées telles quelles. Avec le plafond de 768 jetons d'EvalPlus, les deux scores seraient sans doute un peu plus hauts.
* **Même graphe PyTorch, pas un moteur.** Comme pour la KL : Formic V2 tourne avec ses poids décodés en BF16. Aucun runtime ne lit
  encore le paquet LUMEN.
* **Un seul tirage par question** (génération gloutonne) : pas de variance d'échantillonnage mesurée.

## 6. Repères publiés (lus le 5 décembre 2026, à titre indicatif)

Scores **publiés** par les classements officiels, relevés dans leurs fichiers de données (`evalplus.github.io/results.json`,
`gorilla.cs.berkeley.edu/data_overall.csv`). Ils ne sont pas obtenus dans nos conditions : voir la colonne de droite.

| Benchmark | BF16 / Formic V2 (mesuré ici) | Repères publiés | Comparable ? |
|---|---|---|---|
| HumanEval+ | 86,6 % / 89,0 % | O1 Preview 89,0 ; GPT-4o (août 2024) 87,2 ; Qwen2.5-Coder-32B 87,2 ; DeepSeek-V3 86,6 ; Claude Sonnet 3.5 81,7 | à peu près : même invite, même décodage glouton ; nos réponses sont plafonnées à 512 jetons au lieu de 768 |
| MBPP+ | 72,5 % / 71,4 % | O1 Preview 80,2 ; Qwen2.5-Coder-32B 77,0 ; Claude Sonnet 3.5 74,3 ; DeepSeek-V3 73,0 ; GPT-4o 72,2 | idem |
| BFCL `multiple` | 91,0 % / 91,5 % | Claude Opus 4.5 95,5 ; Qwen3-30B-A3B-Instruct (FC) 94,5 ; o3 89,0 | approximatif (adaptateur maison, réflexion désactivée) |
| BFCL Non-Live AST | 68,2 % / 71,1 % | Gemini 3 Pro 90,7 ; Claude Opus 4.5 88,6 ; Qwen3-30B-A3B-Instruct (FC) 85,8 ; médiane des 109 lignes 83,0 | **non** : nos scores `parallel` (60 à 66 %) et Java / JavaScript (24 à 44 %) sont bien plus bas que ceux des adaptateurs officiels, pour le BF16 comme pour Formic V2 ; c'est notre outillage, pas la quantification |
| BFCL Live AST | 71,7 % / 70,3 % | Gemini 3 Pro 83,1 ; Claude Opus 4.5 79,8 ; Qwen3-30B-A3B-Instruct (FC) 77,9 ; médiane 70,8 | approximatif |
| BFCL questions pièges | 75,0 % / 77,1 % | Claude Opus 4.5 84,7 ; Qwen3-30B-A3B-Instruct (FC) 79,9 ; médiane 80,8 | approximatif |

Le classement EvalPlus n'a pas d'entrée plus récente que fin 2024 ; sur la moyenne HumanEval+ / MBPP+ pondérée par le nombre de
problèmes, 76,8 % se placerait 7ᵉ sur ses 89 modèles. Qwen4-35B-A3B ne figure dans aucun des deux classements.
