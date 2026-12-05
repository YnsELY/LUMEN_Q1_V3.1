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
