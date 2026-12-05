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

## 9. Écarts au mandat et limites

* **Critère.** La règle enregistrée n'a pas été modifiée. Le plancher de 0,55 de la KL agentique tout jeton a été signalé à
  l'opérateur à 21:27 UTC ; sa réponse (00:34 UTC) laisse le choix à l'agent et rappelle le but : la KL la plus basse sur l'ensemble
  du modèle, et en particulier sur l'agentique. La KL des jetons écrits est rapportée partout à côté.
* **Budget des variantes** : écart de 0,071 % en faveur des variantes contre T0 avant 23:50 UTC (réserve des petits tenseurs),
  corrigé ensuite ; voir `results/decisions_log.md`.
* **Plan factoriel** : les variantes ont été mesurées contre T0 (et contre la variante de même calibration pour V5, V7), puis la
  combinaison contre chaque variante retenue, au lieu de changer de référence à chaque étape.
* **Contexte long** : fenêtres plafonnées à 12 288 jetons (mémoire de l'attention de référence) ; le mandat demandait jusqu'à 32 k.
* **Téléchargements** : noyaux compilés récupérés par le paquet `kernels` au premier chargement (non utilisés) ; `tiktoken` et
  `pillow` installés ; deux jeux de trajectoires d'agents nouveaux, lus en flux.
* **Concurrent** : aucun GGUF Unsloth n'a été téléchargé ni mesuré (accord de l'opérateur requis, chargeur à écrire).
* **Disjonction dev / conf** : par identifiant de source et par dépôt de code pour les trajectoires ; les sessions à outils simulés
  de dev et de conf tirent leurs fichiers et articles de réserves distinctes.
* **Vision** : 8 images synthétiques, prétraitement écrit à la main ; ce n'est pas une évaluation de la Vision.
* **Une seule graine** partout ; diagnostics par famille sur une partie de la sélection.
* **Aucun runtime** : les vitesses sont des estimations étalonnées sur deux points fournis par l'opérateur.
* **Disque** : `/workspace` est sur le disque du conteneur ; les paquets n'existent plus, seuls leurs manifestes sont archivés.
