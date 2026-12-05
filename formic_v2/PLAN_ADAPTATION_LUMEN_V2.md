# Formic V2 — Plan d'adaptation de la recette LUMEN à Qwen4-35B-A3B

**4 décembre 2026, 21h35 UTC — pod RunPod, 1 × RTX PRO 6000 Blackwell 96 Go.** Mandat : `PROMPT_AGENT_FORMIC_V2_QWEN4.md` § 5.
Écrit **avant toute variante** : seuls ont tourné le chargement et les vérifications du professeur, les générations du professeur, les
caches du professeur, un test de fumée de la passe, le criblage de la table PLE et le diagnostic de sensibilité. Le témoin T0 est en
cours au moment où ce plan est écrit ; aucun de ses résultats n'est connu.

> Vocabulaire : **mesuré** (cette campagne, fichiers bruts dans `formic_v2/results/`), **publié** (par un tiers, non reproduit),
> **estimé** (calcul de ma part), **non testé**. KL et accord top-1 ne sont pas des pourcentages de capacités.

## 1. Ce que l'on sait déjà (mesuré)

| Point | Valeur | Fichier |
|---|---|---|
| Modèle | `Qwen/Qwen4-35B-A3B`, révision `849378c8db0d4537b7c6731738147378729d8920`, 33 fichiers safetensors, 113,65 Go, 56,82 Mds de poids | `results/env.json`, `results/checkpoint_headers_qwen4.json` |
| Architecture | native dans Transformers 5.26.0 (`models/qwen4_moe`) ; aucun code de modèle distant exécuté ; tokeniseur officiel importé par son chemin | `lab/q4_model.py` |
| Cœur en VRAM (tout sauf table PLE et Vision) | 35,90 Mds de poids, dont experts routés 32,21, DeltaNet 1,01, MTP 0,86, tête 0,51, `embed` 0,51, connexions hyper 0,34, QSA 0,27, expert partagé 0,13 | `results/inventaire_qwen4.json` |
| Table PLE | 160 003 584 lignes × 128 = 20,48 Mds de poids, 40,96 Go en BF16, en RAM ; toutes les lignes ont une RMS proche de 0,246 | `results/teacher_cache.json` |
| Poids lus par jeton généré | 3,32 Mds (experts actifs 30 %, le reste est lu en entier à chaque jeton) | `results/inventaire_qwen4.json` |
| Forward du professeur | ~8 000 jetons/s (lots de 8 × 2048) ; pic 72,8 Gio sur une fenêtre de 12 288 jetons | `results/c0_verif.json`, `results/teacher_cache.json` |
| Graphe | déterministe à lots identiques (KL 0,00000 contre son cache) ; **plancher entre exécutions équivalentes** (lot de 1 contre lot de 8, mêmes poids) : KL 0,012 sur le texte brut | `results/teacher_cache.json` |
| **Plancher agentique** | professeur contre lui-même (lot de 2 contre lot de 1) : KL agentique **0,553**, dont jetons écrits 0,015 et jetons lus 0,646 | `results/diag_sensibilite_lue.json` |
| Passe | couche par couche, ~12 s par couche pour 1,31 M jetons ; relecture d'un paquet d'essai : 2 096 matrices, 0 différence | journaux `004_smoke_pass`, `007b_T0` |

### Le plancher agentique et ce qu'il change

Sur Qwen4, aux positions que le modèle **lit** dans une conversation rendue au gabarit (réponses d'outil, déclarations d'outils, message
système, texte de l'utilisateur), la distribution de sortie du professeur est **chaotique** : toute perturbation des états internes
au-dessus de l'arrondi BF16 la déplace d'environ 0,65 de KL, **quelle que soit sa taille** (bruit numérique 0,646 ; table PLE à 8 bits
0,620 ; à 6 bits 0,627 ; à 4 bits ~0,67 ; `embed` seul à 6 bits 0,637). Aux positions que le modèle **écrit**, le plancher est de 0,015,
comme sur le texte brut. Une perturbation de la tête seule ne produit rien (0,0004) : le phénomène est dans la dynamique des états.
Hypothèse (**non testée**) : ces positions ne portent pas de perte pendant le post-entraînement (le codeur officiel les marque
`trainable=False`), leurs sorties ne sont donc pas contraintes.

Conséquences pour ce plan :
1. La KL agentique tout jeton ne peut pas descendre sous ~0,55 ; elle se lit comme « plancher + ce que la quantification ajoute ».
2. Le critère principal enregistré (`results/criteres.json`) reste la **KL agentique tout jeton** : il n'est pas modifié sans l'accord de
   l'opérateur (question posée à 21h27 UTC). Chaque comparaison rapporte aussi la **KL agentique des jetons écrits**, et dit ce que
   ce second critère aurait choisi.
3. Les leviers du mandat qui visent les jetons lus (calibration riche en réponses d'outil, pondération des segments lus) sont
   mesurés, mais leur effet attendu sur la KL tout jeton est limité par le plancher ; ceux qui visent les jetons écrits dans un
   contexte d'agent comptent pour l'usage.

## 2. Recette de départ : le témoin T0 (mandat § 6.1)

F1 + V4 transposée, sans rien d'autre.

| Élément | T0 |
|---|---|
| Quantifieur | E8 doublé, pas FP16 par ligne = multiplicateur × RMS de la ligne, LDLQ par blocs de 8 colonnes, 7 candidats, amortissement 1 % |
| Objectif | erreur de sortie locale, symétrique, entrées de l'**élève**, couche par couche (retour à l'ordre de F1 : la pile de Qwen4 n'a ni boucle ni résidu d'attention) |
| Ordre dans une couche | [PLE] → connexion hyper de l'attention → projections d'entrée du bloc (même Gram) → projection de sortie → connexion hyper du MoE → `gate_up` des experts et `gate`/`up` du partagé → `down` des experts et du partagé |
| Experts routés | Gram par expert, non pondéré ; seuil n_min = 4 × dimension d'entrée (8 192 pour `gate_up`, 2 048 pour `down`), sinon E8 au plus proche |
| Expert partagé | traité comme un MLP dense (Gram de tous les jetons) |
| Multiplicateurs (V4) | experts routés m = 0,943630 ; expert partagé, DeltaNet, QSA, `embed`, tête : m / 2 = 0,471815 (+1 bit) ; calés sur 11,0 Go par l'estimation E8 au plus proche (`results/rtn_curves.json`) |
| Bit à bit en BF16 | connexions hyper (339,7 M poids, 0,679 Go), routeurs, indexeur QSA (13,1 M), projections PLE (21,0 M), `in_proj_a` / `in_proj_b`, `block_inject_weight`, `shared_expert_gate`, normes, convolutions, `A_log`, `dt_bias` |
| `embed` | E8 au plus proche, sans rétroaction |
| Tête | LDLQ sur le Gram des états finaux mélangés de l'élève |
| Calibration | `cal_w` : 640 documents × 2048 = 1 310 720 jetons ; 35 % conversations, outils et raisonnement rendus au gabarit de Qwen4 (UltraChat, ToolACE, glaive-function-calling-v2, OpenThoughts-114k, glaive reasoning-v1-20m), 20 % code, 15 % Wikipedia en, 15 % Wikipedia en 7 langues, 10 % MetaMathQA, 5 % FineWeb-Edu ; un document brut sur deux commence par `<|endoftext|>` |
| MTP | E8 au plus proche à 4 bpw visés : 429 335 423 octets réels (3,991 bpw), compté dans le cœur |
| Vision | E8 au plus proche à 5 bpw visés : 279 380 734 octets réels (4,995 bpw), hors cœur |
| Table PLE | E8 au plus proche, **un pas pour toute la table**, 4 bits (≈ 10,24 Go en RAM ou SSD), hors cœur ; règle choisie au criblage (`results/ple_choice.json`) |
| Apprentissage | aucun |

**Budget de référence de la phase C** : le cœur réel de T0 (fichiers FE8 du texte + petits tenseurs bruts + bloc MTP), visé à 11,0 Go.
Sa valeur mesurée devient `B_ref` ; toutes les variantes visent `B_ref` avec les rapports LDLQ / au plus proche mesurés sur T0, la tête
absorbant le reliquat.

## 3. Variantes retenues

Toutes au budget `B_ref`, table PLE à 4 bits identique, évaluées sur la sélection P-Q dev puis scellées sur P-Q conf sans affichage.
Coût mesuré d'une variante : passe ~9 min + sélection 1,5 min + confirmation scellée 1,5 min + relecture 0,5 min ≈ **0,25 h** (0,7 $).

| Ordre | Id | Changement par rapport à la référence courante | Hypothèse | Coût |
|---:|---|---|---|---:|
| 0 | **T0** + diagnostic | témoin ; puis une famille remise au professeur à la fois, une famille quantifiée seule à la fois, indexeur et connexions hyper criblés au plus proche | établit `B_ref`, les rapports LDLQ / au plus proche, la sensibilité par famille et par bloc de couches | 0,6 h |
| 1 | **V1-hc** | connexions hyper (`input_mix_weight_down` / `up`, 339,7 M poids) en E8-LDLQ sur leurs entrées réelles, au multiplicateur fin ; octets libérés rendus à toutes les familles | elles pèsent 6,2 % du cœur et **37 % des octets lus par jeton** en BF16 (0,68 sur 1,85 Go) ; si la KL le permet, c'est un gain de KL (experts +0,1 bit) **et** de vitesse | 0,25 h |
| 2 | **V2-cal** | calibration `cal_A` (633 documents) : `cal_w` réduite au prorata + 59 documents de trajectoires réelles d'agents de code (OpenHands, SWE-smith) + 94 documents de sessions écrites par le professeur avec outils simulés ; 179 k jetons de réponses d'outil, 83 k de déclarations | hypothèse H1 de V1.5 : Gram peu représentatifs sur le texte d'outil | 0,25 h |
| 3 | **V3-alloc** | multiplicateurs par famille (et par bloc de 10 couches pour les experts) tirés de la **sensibilité mesurée** : KL isolée de la famille / nombre de poids ; décalage de débit ½·log2 du rapport à la moyenne, borné à ±1 bit ; prédiction vérifiée avant d'être crue | levier de V4 généralisé ; méthode différente des deux allocations écartées en V7 (modèles non prédictifs) | 0,25 h |
| 4 | **V4-spec** | lignes des jetons de contrôle et de rôle de `embed` et de la tête au pas ÷ 4 (+2 bits, < 2 Mo) | hypothèse H2 de V1.5 (jetons spéciaux) | 0,25 h |
| 5 | **V5-pond** | Gram pondéré par jeton dans les documents étiquetés de `cal_A` : (a) jetons écrits × 3, (b) réponses d'outil × 3 | objectif recentré sur ce que le modèle écrit, ou sur ce qu'il lit ; sans apprentissage | 0,5 h |
| 6 | **V6-couv** | calibration doublée (1 280 documents) si plus de 5 % des experts restent sous le seuil n_min dans T0 | couverture des 256 experts | 0,3 h |
| 7 | **R** | combinaison des variantes retenues = recette Formic V2 | — | 0,25 h |

Règle de décision (enregistrée dans `results/criteres.json` avant toute mesure, recopiée du mandat § 2 bis) : une variante n'est retenue
que si elle baisse la **KL agentique** de la sélection au-delà de son intervalle de confiance **et** ne dégrade pas la **KL globale**
(moyenne des 8 domaines) au-delà du sien ; en cas d'égalité sur l'agentique, la KL globale départage. IC à 95 % par bootstrap apparié
des fenêtres (2 000 tirages, stratifié par domaine). La référence d'une variante est la meilleure variante déjà retenue.
Exception annoncée ici : **V1-hc** est aussi jugée sur la vitesse ; si elle ne dégrade ni la KL agentique ni la KL globale au-delà de
leurs intervalles, elle est retenue pour la grille même sans gain de KL (elle retire 0,47 Go des octets lus par jeton, estimé), et
ce choix est signalé comme tel.

## 4. Protocole d'évaluation (mandat § 6.2)

* **Professeur** : BF16, logits sur les 248 320 entrées, KL(professeur ‖ élève) exacte en nats, accord top-1. États finaux du professeur
  en cache aux positions notées, rejoués avec sa tête d'origine. Mêmes lots pour le professeur et l'élève.
* **P-Q, sélection (dev)** : 150 fenêtres, 462 560 jetons. **P-Q, confirmation (conf)** : 154 fenêtres, 499 199 jetons, scellée.
  Disjointes entre elles et de la calibration par identifiant de source ; trajectoires d'agents découpées **par dépôt de code** ;
  filtre de 13 mots de la calibration contre dev et conf.
* **Agentique** : 66 fenêtres en dev, 70 en conf. Conversations existantes (ToolACE, glaive, OpenHands, SWE-smith) **et** sessions
  écrites par le BF16 (contextes ToolACE et glaive, outils nombreux, agent de code et agent de recherche sur outils simulés), avec
  et sans pensée, jusqu'à 12 288 jetons. KL par segment d'après les segments du codeur officiel : texte du modèle, raisonnement,
  appels d'outil, utilisateur, déclarations d'outils, réponses d'outil, système, jetons spéciaux ; KL des jetons écrits et des jetons lus.
* **Autres domaines** : raisonnement (réponses écrites par le professeur), code, mathématiques, conversation, multilingue (16 fenêtres
  dont 4 en français), encyclopédique, long contexte (12 288 jetons, positions notées ≥ 8 192).
* **Comportement** : 246 tâches d'appel d'outil en glouton ; taux d'appels qui se parsent, d'outils attendus, d'appels valides, et
  d'appels identiques à ceux du BF16 (référence BF16 : 86,6 % / 78,0 % / 56,9 %, `results/toolcalls_BF16.json`).
* **Octets** : fichiers réels du codec FE8 ; chaque paquet de la grille est relu depuis ses fichiers et comparé bit à bit aux poids évalués.

## 5. Phase D (après le gel de la recette)

* Cinq tailles de cœur avec la recette R : ~6,5, ~9, ~11, ~13, ~15 Go (seuils : cartes de 8, 12, 16 et 24 Go). Une passe complète
  par taille (0,25 h), plus la vérification d'appels d'outil (~0,1 h par taille).
* Courbe de la table PLE : 2, 3, 4, 6, 8 bits, cœur fixé (1,5 min par point ; fichiers réels pour le débit retenu).
* Taux d'acceptation du MTP quantifié (classe `MtpModel` native de Transformers) pour le modèle de vitesse.
* Lecture unique de la confirmation sur le témoin et la recette gelée ; grille de décision.

## 6. Écarté ou seulement décrit

| Piste | Décision | Raison |
|---|---|---|
| Réglage des échelles et des normes par KL (distillation) | **non exécuté** (interdit) ; à chiffrer dans l'analyse | mandat § 0 |
| Rotations | décrites seulement | exigeraient un support dans le runtime |
| Arrondi « deux côtés » avec retour sur les sorties de couche | décrit ; exécuté seulement s'il reste du temps après la grille | n'est une variante de l'objectif LDLQ existant que sous sa forme pondérée (V5) |
| Débit de la table PLE par fréquence des n-grammes | écarté pour cette phase | les lignes ont toutes la même norme et la KL répond très peu au débit de la table (0,62 à 8 bits, 0,67 à 4 bits sur les jetons lus ; jetons écrits au plancher) |
| Allocation transplantée, modèle Fisher × pivots, pondération Fisher des pas | non reprises | échecs de V7 |
| Fenêtres de 32 k jetons | non mesurées | l'attention de référence de PyTorch coûte ~107 octets par élément (lot × T²) : 12 288 jetons est le plafond sûr avec 71 Go de poids en VRAM |
| GGUF concurrent (Unsloth) | non téléchargé | exige l'accord de l'opérateur (§ 3.4) et un chargeur de déquantification pour cette architecture (~1 h) |

## 7. Plan mémoire du pod (mandat § 3.1)

* Professeur : 70,97 Go sur le GPU, table PLE 40,96 Go en RAM (placement manuel, sans crochets `accelerate`).
* Passe : toutes les couches descendent en RAM (17 s), puis une couche à la fois sur le GPU (1,75 Go). États de calibration de
  l'élève sur le GPU : 640 × 2048 × 8192 en BF16 = 20,0 Gio, mis à jour en place ; mélanges (5,4 Gio) et entrées de la projection de
  sortie (10,7 Gio) gardés le temps d'une couche ; Gram des experts 4,3 Gio. Pic mesuré : 75,5 Gio (au début, modèle encore entier
  sur le GPU). Retour des couches sur le GPU : 5 s. Restauration du professeur depuis les safetensors : 5 à 8 s.
* Table PLE de l'élève : quantifiée à la volée sur les lignes lues (fonction déterministe de la ligne) ; jamais sur le GPU en entier.
* Disque : 135 Go libres ; un seul paquet candidat à la fois (~11 Go), manifestes conservés dans `results/manifests/`.
* **Points de reprise** : état de la passe après chaque couche (`<vid>.state.json`) et fichiers FE8 déjà écrits ; une passe perdue
  coûte au plus ~10 min.
* **Risque signalé** : `/workspace` est sur le disque du conteneur (`overlay`), pas sur un volume monté à part ; une archive d'export
  est préparée dès la fin de la phase C.

## 8. Budget d'heures et de dollars (2,72 $/h, crédit 40 $)

| Étape | Heures de pod | Cumul | Dollars cumulés |
|---|---:|---:|---:|
| C0 + données + générations du professeur + caches + diagnostics (fait) | 1,6 | 1,6 | 4,4 |
| T0, appels d'outil, diagnostic par famille | 0,6 | 2,2 | 6,0 |
| Variantes V1 à V6 (au plus 7 passes) | 1,9 | 4,1 | 11,2 |
| Recette R, appels d'outil, gel, confirmation | 0,5 | 4,6 | 12,5 |
| Phase D : 4 tailles de plus, appels d'outil, courbe PLE, MTP, Vision | 2,0 | 6,6 | 18,0 |
| Rédaction (analyse, recette, grille, rapport), archive d'export | 1,0 | 7,6 | 20,7 |
| Marge (reprises, imprévus) | 2,0 | 9,6 | 26,1 |

Le plan tient dans le crédit avec ~14 $ de reste. Seuil d'alerte : 5 $ restants (12,9 h de pod).
