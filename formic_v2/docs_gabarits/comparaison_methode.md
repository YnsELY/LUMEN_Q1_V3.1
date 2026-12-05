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
