# Formic V2 — Analyse de l'architecture de Qwen4-35B-A3B au regard de la recette LUMEN

**4 décembre 2026 — pod RunPod, 1 × RTX PRO 6000 Blackwell 96 Go.** Livrable 1 du mandat `PROMPT_AGENT_FORMIC_V2_QWEN4.md` (§ 4).
Code lu : `transformers/models/qwen4_moe/modeling_qwen4_moe.py` (Transformers 5.26.0, 2 779 lignes, lu en entier). Mesures : `formic_v2/results/`.

> Vocabulaire : **mesuré** (cette campagne, fichiers bruts dans `results/`), **publié** (par un tiers, non reproduit), **estimé**
> (calcul de ma part), **non testé**. KL et accord top-1 ne sont pas des pourcentages de capacités.

## Réponse en une page

1. **La recette LUMEN se transpose** : E8 doublé, pas FP16 par ligne, LDLQ par blocs de 8, objectif local symétrique sur les entrées de
   l'élève, Gram par expert, codec FE8, sans apprentissage. La pile de Qwen4 n'a ni boucle ni résidu d'attention : on revient à la
   passe **couche par couche** de F1. Une passe complète sur 1,31 M jetons prend **8,6 min** (mesuré), contre 72 min pour V1.5.
2. **Ce qu'il faut adapter** : (a) les quatre flux résiduels et leurs « connexions hyper », des portes apprises de 339,7 M poids qui
   sont lues en entier à chaque jeton et qui sont **la famille la plus sensible par poids** ; (b) la table PLE, qui se quantifie à la
   volée, ligne par ligne, avec un pas unique ; (c) 256 petits experts par couche, dont 6,4 % restent sous le seuil de couverture
   avec 1,31 M jetons ; (d) l'indexeur de l'attention creuse, qui n'agit qu'au-delà de 2 048 jetons.
3. **Où la KL se perd** (témoin à 11,02 Go de cœur) : dans les **experts routés**, à 2,20 bpw. Les remettre au professeur divise la KL
   hors agentique par 2,5 (0,236 → 0,096) et la KL des jetons écrits par 2,4 (0,074 → 0,031). DeltaNet, QSA et la tête pèsent peu en
   valeur absolue mais restent 3,7 à 5,1 fois plus sensibles par poids que les experts.
4. **La KL agentique « tout jeton » a un plancher de 0,55 qui ne vient pas de la quantification.** Le professeur comparé à lui-même,
   poids identiques, dans un lot de 2 au lieu de 1, s'écarte de KL 0,553 sur l'agentique : 0,646 sur les jetons qu'il **lit**
   (réponses d'outil, déclarations d'outils, système, utilisateur), 0,015 sur les jetons qu'il **écrit**. Toute perturbation des
   états internes déclenche cet écart, presque indépendamment de sa taille. Ce que l'agent écrit se mesure proprement ; la KL des
   jetons lus mesure surtout ce chaos.
5. **Qwen4 est plus sensible qu'Inkling au même débit** : KL globale 0,343 à 2,26 bpw moyens, là où V1.5 avait 0,058 à 2,49 bpw. Ce
   modèle n'active que 3,3 Mds de poids par jeton ; la taille cible devra être choisie en conséquence (grille).

## 1. Ce qui a été vérifié à l'installation (C0, mesuré)

| Point | Résultat | Fichier |
|---|---|---|
| Pod | RTX PRO 6000 Blackwell, 97 887 Mio, pilote 595.112.07, CUDA 12.8 (PyTorch 2.11.0+cu128, `sm_120` présent) ; RAM du conteneur 188 Go ; 13,6 cœurs ; disque 250 Go, 135 Go libres | `results/env.json` |
| Produit de matrices BF16 | erreur relative 2,9·10⁻³ en BF16, 1,6·10⁻⁷ en FP32 contre le FP64 du CPU | `results/c0_verif.json` |
| Dépôt du modèle | `Qwen/Qwen4-35B-A3B`, révision `849378c8db0d4537b7c6731738147378729d8920`, Apache-2.0 ; 33 fichiers safetensors, 113 646 722 552 octets ; 1 466 tenseurs, 56 823 261 843 poids | `results/checkpoint_headers_qwen4.json` |
| Architecture | native dans Transformers 5.26.0 ; **aucun code de modèle distant**. Les 4 fichiers `.py` du dépôt ont été lus avant exécution : `tokenization_qwen4.py` et `encoding_qwen4.py` (tokeniseur et gabarit, exécutés, importés par leur chemin), `processing_qwen4.py` (processeur d'images, non exécuté), `qwen4_detector.py` (analyseur d'appels d'outil pour SGLang, non exécuté) | `lab/q4_model.py` |
| Gabarit | identique jeton pour jeton à l'exemple de `README-tokenizer.md` | journal `001_c0_verif` |
| Générations du BF16 | avec pensée, sans pensée, appel d'outil avec et sans pensée : conformes à la fiche (bloc `<think>`, balisage `<tool_call><function=…><parameter=…>`) | `results/c0_verif.json` |
| Mémoire mesurée | 70,97 Go sur le GPU (experts 64,43 ; DeltaNet 2,02 ; `embed` 1,02 ; tête 1,02 ; Vision 0,89 ; connexions hyper 0,68 ; QSA 0,55 ; expert partagé 0,25 ; routeurs, indexeur, projections PLE, petits tenseurs 0,12), table PLE 40,96 Go en RAM | `results/env.json` |
| Écart avec les chiffres publiés | le bloc MTP pèse **0,859 Md** de poids (1,72 Go en BF16), pas ~2 Mds ; il n'est pas chargé par `Qwen4MoeForConditionalGeneration` (classe `MtpModel` à part) ; « 72,7 Go en VRAM » = 70,97 + 1,72 | en-têtes |

Deux incidents d'installation, signalés à l'opérateur : (1) au premier chargement, le paquet `kernels` a téléchargé de lui-même quatre
paquets de noyaux compilés du Hub (`kernels-community/{activation, einops, fla, mamba-ssm}`, ~826 Mo) ; ils n'ont pas été chargés, et
le serveur tourne depuis avec `USE_HUB_KERNELS=NO` et `HF_HUB_OFFLINE=1` (implémentations PyTorch du fichier de modèle seulement) ;
(2) `device_map="auto"` plaçait la table PLE sur le GPU et déchargeait 18 Go de couches : placement manuel dans `lab/q4_model.py`.
Image : non vérifiée à ce stade (le processeur d'images demande `torchvision`, absent de l'environnement).

## 2. Inventaire des tenseurs (mandat § 4.1, mesuré sur les en-têtes)

| Famille | Tenseurs | Poids | Go en BF16 | Où à l'inférence | Lecture | Poids lus par jeton généré |
|---|---:|---:|---:|---|---|---:|
| Experts routés (`mlp.experts.gate_up_proj` [256, 1024, 2048], `down_proj` [256, 2048, 512]) | 80 | 32 212 254 720 | 64,425 | VRAM | 8 experts sur 256 par couche | 1 006 632 960 |
| Table PLE (`ple.ple_embedding.ngram_embedding`, 128 fragments de [1 250 028, 128]) | 128 | 20 480 458 752 | 40,961 | RAM ou SSD | 16 lignes de 128 par jeton | 2 048 |
| DeltaNet (`in_proj_qkv` [8192, 2048], `in_proj_z` [4096, 2048], `out_proj` [2048, 4096] ; 30 couches) | 90 | 1 006 632 960 | 2,013 | VRAM | en entier | 1 006 632 960 |
| MTP (une couche QSA + MoE complète, `fc_embedding`, `fc_hidden`, mélangeur) | 31 | 858 624 768 | 1,717 | VRAM | 1 couche par jeton proposé | — |
| Tête (`lm_head` [248 320, 2048]) | 1 | 508 559 360 | 1,017 | VRAM | en entier | 508 559 360 |
| `embed_tokens` [248 320, 2048] | 1 | 508 559 360 | 1,017 | VRAM ou RAM | 1 ligne | 2 048 |
| Vision (27 blocs, 1152) | 333 | 446 571 248 | 0,893 | VRAM ou RAM | une fois par image | — |
| Connexions hyper (`input_mix_weight_down` [256, 8192], `up` [8192, 256] ; 81 connexions) | 162 | 339 738 624 | 0,679 | VRAM | en entier | 339 738 624 |
| QSA (`q_proj` [8192, 2048], `k_proj`, `v_proj` [512, 2048], `o_proj` [2048, 4096] ; 10 couches) | 40 | 272 629 760 | 0,545 | VRAM | en entier | 272 629 760 |
| Expert partagé (`gate_proj`, `up_proj` [512, 2048], `down_proj` [2048, 512]) | 120 | 125 829 120 | 0,252 | VRAM | en entier | 125 829 120 |
| Routeurs (`mlp.gate.weight` [256, 2048]) | 40 | 20 971 520 | 0,042 | VRAM | en entier | 20 971 520 |
| Projections PLE (`key_proj` [8192, 2048], `value_proj` [2048, 2048]) | 2 | 20 971 520 | 0,042 | VRAM | en entier | 20 971 520 |
| Indexeur QSA (`index_qk_proj` [640, 2048]) | 10 | 13 107 200 | 0,026 | VRAM | en entier | 13 107 200 |
| Petits tenseurs (normes, convolutions, `A_log`, `dt_bias`, `in_proj_a/b`, `block_inject_weight`, `shared_expert_gate`) | 428 | 8 352 931 | 0,017 | VRAM | en entier | 8 352 931 |

* **Cœur en VRAM** (tout sauf table PLE et Vision) : **35,896 Mds** de poids, dont 35,038 pour le texte et 0,859 pour le MTP.
* **Poids lus par jeton généré : 3,323 Mds** (estimé à partir des formes). Les experts actifs n'en font que 30 % : 70 % sont des
  matrices lues en entier à chaque jeton (DeltaNet 30 %, tête 15 %, connexions hyper 10 %, QSA 8 %, expert partagé 4 %).
* **Octets lus par jeton généré** (estimés ; `results/inventaire_qwen4.json`) : BF16 6,65 Go ; témoin à 11 Go (experts 2,2 bpw,
  denses 3,2 bpw, connexions hyper en BF16) **1,85 Go**, dont 0,68 Go pour les seules connexions hyper ; les mêmes à 4 bpw : 1,38 Go.
* À la requête seulement : Vision. Jamais en VRAM : table PLE (16 lignes × 128 valeurs par jeton, soit 4 096 octets en BF16).

## 3. Ce qui se transpose sans changement (mandat § 4.2)

| Pièce | Recette | Vérification |
|---|---|---|
| Projections d'entrée de DeltaNet (`in_proj_qkv`, `in_proj_z`) | LDLQ, **même Gram** (elles lisent toutes le mélange 2048 de la connexion hyper), comme F1 | passe T0 ; fichiers relus bit à bit |
| Projection de sortie de DeltaNet (`out_proj`) | LDLQ sur le Gram de son entrée réelle (sortie normalisée et portée, 4096), capturée après quantification des projections d'entrée | idem |
| Projections QSA (`q_proj` qui porte aussi la porte de sortie, `k_proj`, `v_proj`, puis `o_proj`) | comme l'attention de V1.5 | idem |
| Experts routés | Gram par expert sur les jetons routés (routage de l'élève), seuil n_min = 4 × dimension d'entrée, sinon E8 au plus proche ; `gate_up` puis `down` avec le Gram recalculé | idem ; 20 480 matrices |
| `embed_tokens` | E8 au plus proche, sans rétroaction | idem |
| `lm_head` | LDLQ sur le Gram des états finaux de l'élève | idem ; ici l'entrée de la tête est la sortie du mélangeur final (pas de norme finale séparée) |
| Codec FE8 | inchangé ; fichiers réels = coût idéal − 0,06 % (2,2597 contre 2,2610 bpw sur T0) | `results/pass_T0.json` |

Rapports bits LDLQ / bits au plus proche mesurés sur T0 : experts 1,0022, expert partagé 1,0008, les autres 0,9998–1,0000
(`results/budget_reference.json`). Un seul correctif au quantifieur : le plancher 6·10⁻⁸ de `row_steps` n'est pas représentable en
FP16 ; le pas de calcul différait du pas écrit pour les lignes quasi nulles (constaté à la relecture du bloc Vision). `lab/q4_quant.py`
arrondit de nouveau en FP16 après le plancher ; `formic_q.py` reste inchangé.

## 4. Ce qui est nouveau (mandat § 4.3)

### 4.1 Quatre flux résiduels et connexions hyper

* **Code** : `Qwen4MoeTextModel.forward` répète l'embedding quatre fois (`hidden_states.repeat(1, 1, hc_count)`, état de 8192).
  Chaque bloc (attention ou MoE) est précédé d'un `Qwen4MoeTextGatedResidual` : `hc_norm` (RMS par flux) → `input_mix_weight_down`
  (8192 → 256) → `silu(· / 4)` → `input_mix_weight_up` (256 → 8192) → sigmoïde → moyenne pondérée des quatre flux (2048). La
  sortie du bloc est réinjectée dans chaque flux avec un poids `2·sigmoïde(block_inject_weight(état normalisé) / 4)`. Un dernier
  mélangeur (`hyper_connection_mixer`) précède la tête.
* **Conséquence pour le Gram** : tous les linéaires d'un bloc lisent un vecteur de 2048 (le mélange), pas l'état de 8192. Le Gram se
  capture donc à la sortie du mélange, exactement comme l'entrée du mélangeur de F1. Les matrices `down` et `up` de la connexion
  elle-même ont leurs propres entrées : `hc_norm(état)` (8192) et `silu(down / 4)` (256).
* **Portes : bit à bit ou quantifiées ?** Ce ne sont pas des petits tenseurs : 339,7 M poids, 0,68 Go en BF16, soit 6,2 % d'un cœur
  de 11 Go et **37 % des octets lus par jeton** du témoin. Mais elles sont la famille la plus sensible : criblées seules au plus
  proche, à 3,1 bpw elles coûtent 0,122 de KL hors agentique (0,038 sur les jetons écrits), à 4,1 bpw 0,075 (0,022), soit environ
  20 fois la sensibilité par poids des experts (**mesuré**, `results/diag_T0.json`, criblage sans LDLQ). Elles demandent donc un
  débit élevé (~6 bits). Variantes V1-hc (3,1 bpw avec LDLQ) et V1b-hc6 (~6 bpw).
* **État de calibration** : 4 × plus gros que sur un modèle à flux unique (640 × 2048 × 8192 en BF16 = 20,0 Gio). Il tient sur le GPU
  parce que les couches n'y montent qu'une à la fois.

### 4.2 Attention creuse (QSA) et indexeur

* **Code** : `Qwen4MoeTextAttention` (16 têtes de requête, 2 têtes clé-valeur, dimension 256, porte de sortie dans `q_proj`) ;
  `Qwen4MoeTextQSAIndexer` : `index_qk_proj` (2048 → 4 requêtes + 1 clé de 128), clés moyennées par groupes de 4 jetons, score
  ReLU sommé sur les têtes, sélection des 512 meilleurs groupes complets (2 048 jetons) plus les 3 derniers jetons au plus.
* **Mesuré** : tant que la fenêtre fait au plus 2 048 jetons, tous les groupes sont retenus et l'indexeur n'a **aucun effet**. Quantifié
  seul (au plus proche, 3,1 ou 4,1 bpw), il laisse à KL 0 toutes les fenêtres courtes ; sur les fenêtres longues il déclenche le
  chaos des jetons lus (KL agentique 0,506) mais presque rien sur les jetons écrits (0,005) ni sur le texte brut long (0,019).
  Les deux débits donnent le même résultat (effet discret, saturé).
* **Conséquence** : l'indexeur (13,1 M poids, 26 Mo en BF16) reste **bit à bit**. La calibration à 2 048 jetons ne l'exerce pas.
* **Mémoire** : l'attention de référence de PyTorch matérialise un masque et des poids [lot, 16, T, T] ; coût mesuré ~107 octets par
  élément (lot × T²). Avec 71 Go de poids en VRAM, 12 288 jetons est le plafond sûr d'une fenêtre d'évaluation ; 32 k n'est pas mesuré.

### 4.3 Gated DeltaNet (30 couches sur 40)

* **Code** : `Qwen4MoeTextGatedDeltaNet` : `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, convolution en profondeur (noyau 4),
  règle delta par morceaux de 64 en FP32, norme portée, `out_proj`. 32 têtes de valeur, 16 têtes de clé, dimension 128.
* Mêmes points que F1. `in_proj_a` et `in_proj_b` (32 × 2048, portes d'oubli et d'écriture, 3,9 M poids au total) restent bit à bit,
  comme la convolution, `A_log`, `dt_bias` et les normes.
* **Mesuré** : quantifié seul à 3,11 bpw, DeltaNet coûte 0,066 hors agentique (plancher ~0,02) et 0,022 sur les jetons écrits ; par
  poids, 3,7 fois les experts.

### 4.4 MoE à 256 experts de taille 512

* **Code** : `Qwen4MoeTextSparseMoeBlock` : routeur linéaire sans biais, softmax, 8 meilleurs, poids renormalisés ; expert partagé
  (MLP 2048 → 512 → 2048) multiplié par `sigmoïde(shared_expert_gate)` ; experts stockés en deux tenseurs 3D par couche.
* **Couverture mesurée** (T0, 1,31 M jetons, routage de l'élève) : en moyenne 40 960 jetons par expert et par couche ; médiane
  35 721, 5ᵉ centile 6 749, minimum 0. Nombre effectif d'experts 203 à 219 sur 256 selon la couche. **653 experts sur 10 240 (6,4 %)
  sous le seuil n_min = 8 192 pour `gate_up`**, 132 (1,3 %) sous n_min = 2 048 pour `down` ; ils sont quantifiés au plus proche.
  Les couches 31 à 39 en concentrent le plus (19 à 29 par couche).
* **Expert partagé** : vu par tous les jetons, traité comme un MLP dense ; à 3,13 bpw il est au plancher (0,044 hors agentique).
* **Routeurs** : bit à bit (21,0 M poids, 42 Mo).
* **Surcoût de fichiers** : 20 480 matrices d'experts ; en-têtes et tables ~130 octets, pas FP16 0,008 bpw (`gate_up`) et 0,031 bpw (`down`).

### 4.5 Table PLE

* **Code** : `Qwen4MoeTextNGramEmbedding` : 16 têtes (8 pour le bigramme, 8 pour le trigramme), chacune avec sa table de taille
  première ≥ 10 000 019 ; indice = (mélange XOR des identifiants multipliés) mod taille ; 16 lignes de 128 concaténées (2048).
  `Qwen4MoeTextPLELayer` (couche d'indice 1) : `key_proj` (2048 → 8192), `value_proj` (2048 → 2048), porte
  `sigmoïde(racine signée du produit clé · requête)` par flux, convolution dilatée courte ; le résultat s'ajoute aux quatre flux.
* **Mesuré** : 160 003 584 lignes, dont 498 de remplissage ; **toutes les lignes utiles ont une RMS proche de 0,246** (RMS par tête
  0,2461 à 0,2466) ; aucune ligne nulle ; maximum 2,30. Il n'y a donc ni lignes « jamais vues » repérables par leur norme, ni
  intérêt à un pas par ligne.
* **Adaptation** : (a) **quantification à la volée** : un crochet remplace les lignes lues par leur version E8 décodée ; c'est une
  fonction de la ligne seule, donc identique à une table quantifiée en entier, sans copie de 41 Go ; (b) **un pas pour toute la
  table** au lieu d'un pas par ligne de 128 poids (qui coûterait 0,125 bpw) : à 4 bits, erreur relative 0,0048 contre 0,0057, KL non
  distinguables ; stockée en FE8 par fragments [1, lignes × 128].
* **Sensibilité (criblage, cœur du professeur, un tiers de la sélection)** :

  | Table PLE seule | KL agentique | jetons écrits | jetons lus | code | math |
  |---|---:|---:|---:|---:|---:|
  | 3 bits, pas global | 0,618 | — | — | 0,035 | 0,019 |
  | 4 bits, pas global | 0,577 | 0,013 | 0,671 | 0,015 | 0,017 |
  | 6 bits | 0,537 | 0,015 | 0,627 | 0,008 | 0,015 |
  | 8 bits | 0,532 | 0,016 | 0,620 | 0,008 | 0,015 |
  | plancher (bruit numérique) | 0,553 | 0,015 | 0,646 | 0,009 | 0,017 |

  À 4 bits la table est **au plancher** sur les jetons écrits et sur le texte brut ; à 3 bits le code commence à en souffrir
  (0,035). Dans l'élève complet, remettre la table du professeur ne change rien (KL globale 0,3477 contre 0,3483). La table pèse
  dans la taille sur disque et en RAM, pas dans la VRAM ni dans la vitesse : la courbe complète est en phase D.

### 4.6 MTP et Vision

* **MTP** : 858,0 M poids E8 au plus proche à 3,991 bpw réels, 429 335 423 octets (routeur et normes bruts) ; relu bit à bit.
  Transformers 5.26.0 fournit `MtpModel` et `generate(use_mtp=True)` : le taux d'acceptation est mesuré en phase D.
* **Vision** : 446,2 M poids E8 au plus proche à 4,995 bpw réels, 279 380 734 octets ; relu bit à bit. Non évaluée à ce stade.

### 4.7 Tête de sortie

508,6 M poids lus en entier à chaque jeton (15 % des poids lus). Quantifiée seule à 3,15 bpw : KL 0,0088 sur l'agentique, 0,0036 sur
les jetons écrits, 0,0126 hors agentique. Sa perturbation ne passe pas par les états internes, donc ne déclenche pas le chaos des
jetons lus. Par poids, elle est 5,1 fois plus sensible que les experts : elle mérite un débit plus haut que le leur.

## 5. Où la KL se perd (mandat § 4.4 et § 2 bis point 6, mesuré)

### 5.1 Le plancher : un professeur chaotique sur ce qu'il lit

Mesure (`jobs/010_diag_sensibilite_lue.py`, `results/diag_sensibilite_lue.json`) : cœur du professeur intact, un tiers de la sélection.

| Perturbation | KL agentique | écrits | lus | réponses d'outil | déclarations d'outils | système | utilisateur | code | math |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Aucune** : mêmes poids, lot de 2 copies au lieu de 1 | 0,553 | 0,015 | 0,646 | 0,694 | 0,688 | 0,283 | 0,262 | 0,009 | 0,017 |
| Table PLE × (1 + 10⁻³ · bruit) | 0,524 | 0,012 | 0,612 | 0,664 | 0,645 | 0,237 | 0,232 | 0,007 | 0,015 |
| Table PLE × (1 + 10⁻⁴ · bruit) | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| `embed` seul à ~6 bits (erreur relative 2,8·10⁻⁴) | 0,546 | 0,015 | 0,637 | 0,691 | 0,664 | 0,255 | 0,261 | 0,007 | 0,014 |
| Tête seule à ~6 bits | 0,0004 | 0,0003 | 0,0004 | 0,0003 | 0,0005 | 0,0006 | 0,0004 | 0,0004 | 0,0004 |

* Le graphe est déterministe à lots identiques (KL 0,00000). Une perturbation de 10⁻⁴ disparaît dans l'arrondi BF16 (KL 0) ; à 10⁻³,
  quelques derniers bits basculent et l'écart est déjà celui d'une table PLE à 6 ou 8 bits.
* Entropie moyenne du professeur aux positions notées (nats, probabilité maximale moyenne) : appels d'outil 0,05 (0,98), texte du
  modèle 0,45 (0,85), raisonnement 0,58 (0,80), utilisateur 1,75 (0,70), réponses d'outil 2,26 (0,70), déclarations d'outils 4,25
  (0,48), système 5,83 (0,37).
* Le phénomène dépend de la **profondeur** où entre la perturbation : experts des couches 0–9 seuls 0,93 sur les jetons lus, 10–19
  0,83, 20–29 0,41, 30–39 0,16. Il s'amplifie donc de couche en couche.
* Sur le texte brut, le plancher entre exécutions équivalentes est de 0,009 à 0,027 selon le domaine ; sur le raisonnement et la
  conversation (qui contiennent des messages de l'utilisateur) 0,13 et 0,05.

**Lecture.** Les positions lues ne portent pas de perte dans le post-entraînement (le codeur officiel les marque `trainable=False`) :
l'hypothèse (**non testée**) est que leurs sorties n'y sont plus contraintes. Quoi qu'il en soit, le constat mesuré suffit : la KL
agentique tout jeton d'un modèle quantifié vaut « ~0,55 de chaos + ce que la quantification ajoute », et sa réponse à la taille de la
perturbation est très plate. **La KL qui compte pour l'usage d'un agent est celle des jetons qu'il écrit** (son texte, son
raisonnement, ses appels d'outil) : elle a un plancher de 0,015 et répond normalement au débit. Les sorties aux positions lues ne
sont jamais échantillonnées en usage ; le chaos mesuré là ne se propage pas aux positions écrites qui suivent.

### 5.2 Le témoin T0 par famille (`results/diag_T0.json` ; agentique : une fenêtre sur deux, autres domaines : une sur trois)

| Modèle | KL agentique | écrits | lus | hors agentique | code | math | multilingue | encyclopédique | long |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plancher (bruit numérique) | 0,553 | 0,016 | 0,646 | — | 0,009 | 0,017 | 0,027 | 0,020 | — |
| **Élève T0** (cœur 11,02 Go) | 1,135 | 0,074 | 1,310 | 0,236 | 0,159 | 0,118 | 0,313 | 0,200 | 0,235 |
| T0, experts remis au professeur | 0,854 | 0,031 | 0,990 | 0,096 | 0,045 | 0,042 | 0,093 | 0,065 | 0,082 |
| T0, DeltaNet remis | 1,096 | 0,070 | 1,266 | 0,223 | 0,147 | 0,113 | 0,299 | 0,188 | 0,222 |
| T0, QSA remis | 1,118 | 0,072 | 1,291 | 0,230 | 0,156 | 0,116 | 0,307 | 0,196 | 0,229 |
| T0, expert partagé remis | 1,128 | 0,075 | 1,302 | 0,232 | 0,159 | 0,118 | 0,307 | 0,197 | 0,231 |
| T0, tête remise | 1,126 | 0,071 | 1,300 | 0,223 | 0,154 | 0,111 | 0,292 | 0,182 | 0,214 |
| T0, table PLE remise | 1,133 | 0,075 | 1,308 | 0,236 | 0,153 | 0,118 | 0,309 | 0,202 | 0,236 |
| Professeur + experts seuls (2,20 bpw) | 1,039 | 0,062 | 1,201 | 0,202 | 0,132 | 0,105 | 0,273 | 0,162 | 0,189 |
| Professeur + DeltaNet seul (3,11 bpw) | 0,758 | 0,022 | 0,880 | 0,066 | 0,025 | 0,028 | 0,053 | 0,036 | 0,047 |
| Professeur + QSA seul (3,11 bpw) | 0,674 | 0,017 | 0,783 | 0,050 | 0,013 | 0,021 | 0,036 | 0,026 | 0,031 |
| Professeur + expert partagé seul (3,13 bpw) | 0,627 | 0,015 | 0,728 | 0,044 | 0,011 | 0,016 | 0,032 | 0,022 | 0,027 |
| Professeur + tête seule (3,15 bpw) | 0,009 | 0,004 | 0,010 | 0,013 | 0,006 | 0,006 | 0,020 | 0,017 | 0,022 |
| Professeur + `embed` seul (3,15 bpw) | 0,660 | 0,014 | 0,766 | 0,043 | 0,009 | 0,016 | 0,031 | 0,021 | 0,026 |
| Professeur + table PLE seule (4 bits) | 0,626 | 0,012 | 0,727 | 0,043 | 0,015 | 0,017 | 0,029 | 0,018 | 0,022 |
| Professeur + experts des couches 0–9 seuls | 0,801 | 0,024 | 0,930 | 0,074 | 0,018 | 0,030 | 0,063 | 0,039 | 0,058 |
| Professeur + experts 10–19 seuls | 0,715 | 0,034 | 0,828 | 0,083 | 0,025 | 0,041 | 0,077 | 0,053 | 0,063 |
| Professeur + experts 20–29 seuls | 0,353 | 0,027 | 0,407 | 0,077 | 0,066 | 0,052 | 0,094 | 0,064 | 0,065 |
| Professeur + experts 30–39 seuls | 0,142 | 0,013 | 0,164 | 0,061 | 0,059 | 0,034 | 0,113 | 0,060 | 0,065 |

Lecture, sur les quatre domaines de texte brut (code, math, multilingue, encyclopédique ; plancher moyen 0,018) :

| Famille | Poids | Excès de KL isolé | Excès par milliard de poids | Rapport aux experts | Décalage de débit optimal (estimé) |
|---|---:|---:|---:|---:|---:|
| Experts routés | 32,21 Mds | 0,150 | 0,0047 | 1 | référence |
| DeltaNet | 1,011 Md | 0,017 | 0,017 | 3,7 | +0,9 bit |
| QSA | 0,273 Md | 0,006 | 0,022 | 4,7 | +1,1 bit |
| Tête | 0,509 Md | 0,012 | 0,024 | 5,1 | +1,2 bit |
| Expert partagé, `embed`, table PLE | — | ≤ 0,002 | bruit | — | 0 |

* Les excès isolés **s'additionnent** : somme 0,190 pour un excès de l'élève de 0,180 (texte brut) ; 0,059 pour 0,059 (jetons écrits).
  Par blocs de couches, les quatre excès des experts (0,020 ; 0,031 ; 0,051 ; 0,049) somment à 0,150.
* Le décalage optimal vaut ½·log2 du rapport des sensibilités par poids si la KL d'une famille varie comme 4^(−débit) (**estimé** ;
  c'est l'objet de la variante V3a de le vérifier). Les familles denses sont déjà à +1 bit dans T0 : le modèle en demande +1 de plus.
* **Par profondeur, les deux critères s'opposent** : pour le texte brut, les couches 20–39 comptent 2,5 fois plus que les couches
  0–9 ; pour le chaos des jetons lus, c'est l'inverse (0,93 contre 0,16). Variantes V3b (couches précoces plus fines) et V3c
  (couches tardives plus fines).
* **Agentique, par segment (T0, sélection complète)** : texte du modèle 0,092, raisonnement 0,136, appels d'outil 0,026 ; utilisateur
  0,954, déclarations d'outils 1,374, réponses d'outil 1,295, système 1,220, jetons spéciaux 0,840. Jetons écrits 0,072 (44 483
  positions), jetons lus 1,277 (228 437). Conversations existantes 1,080, sessions écrites par le professeur 1,082.

## 6. Ce que l'analyse tranche (mandat § 4.5) : pistes classées par gain attendu / coût

| Rang | Piste (§ 4.6 du mandat) | Mesure qui l'appuie | Gain attendu | Coût | Décision |
|---:|---|---|---|---|---|
| 1 | **Taille du cœur** (débit des experts) | les experts font 80 % de l'excès | KL ÷ ~4 par bit ajouté aux experts (**estimé**) | 4,0 Go de VRAM par bit | grille de la phase D |
| 2 | **Multiplicateurs par famille** : DeltaNet, QSA, tête à +2 bits | sensibilité par poids 3,7 à 5,1 fois celle des experts | −8 % d'excès (**estimé**) | une passe | V3a |
| 3 | **Connexions hyper en E8 à ~6 bits** | 37 % des octets lus par jeton en BF16 ; sensibilité ~20 × | −10 % d'excès (octets rendus aux experts) et −0,4 Go lus par jeton (**estimé**) | une passe | V1b ; V1 mesure le point à 3,1 bpw |
| 4 | **Allocation par profondeur des experts** | couches tardives 2,5 × pour le texte brut, précoces pour le chaos | −7 % sur le texte brut ou gain sur la KL tout jeton, pas les deux | une passe par direction | V3b, V3c |
| 5 | **Calibration agentique** (trajectoires réelles, sessions du BF16) | hypothèse H1 de V1.5 ; sur Qwen4 l'écart des jetons lus est surtout du chaos | incertain | une passe | V2 |
| 6 | **Couverture des experts** (calibration doublée) | 6,4 % des experts sous le seuil | faible (experts peu routés) | une passe plus longue | V6 |
| 7 | **Pondération du Gram** vers les jetons écrits ou vers les réponses d'outil | objectif recentré | incertain | deux passes | V5 |
| 8 | **Lignes des jetons spéciaux plus fines** | jetons spéciaux 0,84 dans T0, dominés par le chaos | faible | une passe | V4 |
| 9 | Tête par bandes de fréquence | la tête entière pèse 0,012 | < 0,005 | une passe | absorbée par V3a (tête à +2 bits) |
| 10 | Indexeur QSA | 26 Mo en BF16, effet discret | nul | — | reste bit à bit |
| — | Arrondi « deux côtés » | — | 5 à 15 % sur les experts (**estimé**, d'après la littérature) | réécriture de la boucle LDLQ avec un second Gram par expert (sorties) | décrit seulement |
| — | Rotations | — | plus fort à bas débit (**publié**) | support dans le runtime : une transformée par matrice lue, ~3,3 Mds de poids par jeton | décrit seulement |
| — | Réglage des pas et des normes par KL | plus petit gain de NariQ à 3 bits (**publié**) | 5 à 15 % (**estimé**) | ~31,5 M de pas de ligne d'experts ; une époque sur 1,3 M jetons ≈ 3 forwards ≈ 10 min ; 1 à 2 h de pod par taille | **interdit** ; non exécuté |

## 6 bis. Ce que les mesures ont donné (ajouté le 5 décembre, après les phases C et D)

Sélection P-Q dev, à octets de cœur égaux (11,03 Go) pour les variantes ; KL agentique / KL globale contre le témoin, sauf mention.
Détail et intervalles : `RAPPORT_FORMIC_V2_PHASE1.md` § 7 à § 9.

| Rang | Piste | Prévu ci-dessus | **Mesuré** | Suite |
|---:|---|---|---|---|
| 1 | Taille du cœur | KL ÷ ~4 par bit ajouté aux experts | de 11,03 à 14,0 Go (experts 2,24 → 2,91 bpw) : KL des jetons écrits ÷ 1,68, KL globale ÷ 1,51, soit **÷ ~2 par bit**, pas ÷ 4 ; à 21 Go (experts 4,51 bpw) les jetons écrits sont au plancher (0,014 pour 0,015) | grille de 8 tailles |
| 2 | DeltaNet, QSA, tête, expert partagé à +2 bits | −8 % d'excès sur le texte brut | V3a : −3,2 % / −4,1 % (−6 % d'excès sur le texte brut) ; +3 bits (V3d) fait moins bien | **dans la recette** |
| 3 | Connexions hyper en E8 à ~6 bits | −10 % d'excès | V1b : −3,3 % / −7,1 % ; à 3,2 bpw (V1) : −1,1 % / −6,8 % | **dans la recette** |
| 4 | Profondeur des experts | l'un ou l'autre critère, pas les deux | V3b (couches précoces) +1,3 % / +7,6 % ; V3c (couches tardives) +1,6 % / −1,4 % | écartée par la règle |
| 5 | Calibration agentique | incertain | V2b : −4,7 % / −2,7 %, jetons écrits −11,3 % ; doubler les trajectoires réelles (V2c) n'ajoute rien | **dans la recette** |
| 6 | Couverture des experts (calibration doublée) | faible | non exécutée | — |
| 7 | Pondération du Gram | incertain | V5a, V5b, V7 : aucun effet au-delà de l'intervalle | écartée |
| 8 | Lignes des jetons spéciaux plus fines | faible | V4 : +0,5 % / −1,0 % | non retenue |
| — | `embed` plus fin (~6 bpw) | — | V8 : +2,0 % / +3,3 % | écartée |

Les trois pistes retenues s'additionnent : recette R contre le témoin, KL agentique −11,6 %, jetons écrits −25,3 %, KL globale −13,7 %
en sélection ; −11,8 %, −28,0 %, −13,1 % sur la confirmation scellée. Le rang 1 reste de loin le premier levier : passer de 11 à
14 Go de cœur gagne trois fois plus que toute la mise au point de la recette. MTP et Vision quantifiés ont été évalués depuis
(rapport § 9.3 et § 9.4).

## 7. Limites de cette analyse

* Diagnostics par famille sur une partie de la sélection (33 fenêtres agentiques sur 66, un tiers des autres), une seule graine.
* Les sensibilités isolées sont mesurées aux débits de T0 ; le modèle en 4^(−débit) est une hypothèse vérifiée seulement par les
  variantes V3.
* L'origine du chaos des jetons lus n'est pas établie (hypothèse : positions sans perte au post-entraînement). Le plancher est mesuré
  dans le graphe PyTorch de référence de Transformers 5.26.0 en BF16, sans les noyaux du Hub ; un autre moteur peut en avoir un autre.
* Contexte long plafonné à 12 288 jetons ; l'indexeur n'est donc exercé que jusqu'à un rapport de sélection de 6.
* Vision et MTP quantifiés et relus, non encore évalués au moment de cette analyse.
