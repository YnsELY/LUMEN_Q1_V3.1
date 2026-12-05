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

