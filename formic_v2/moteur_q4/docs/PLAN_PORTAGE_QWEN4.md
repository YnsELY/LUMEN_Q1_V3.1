# Formic V2 (Qwen4-35B-A3B) dans Formic Runtime — état et plan du portage

Rédigé le 5 décembre 2026 sur le pod de la campagne Formic V2 (RTX PRO 6000, x86-64), à partir de l'archive
`SAUVEGARDE_formic_mac_20261205.tar.gz` du moteur. Paquet : `formic_v2_coeur14go` (identifiant F14 ; cœur de 14,00 Go, table PLE à
4 bits de 10,24 Go ; branche `formic-v2` de LUMEN_Q1_V3.1).

> Vocabulaire : **mesuré** (fichier dans `LUMEN_Q1_V3.1/formic_v2/results/`), **projection** (calcul, rien n'a tourné), **non fait**.
> Aucun critère n'est encore enregistré pour Qwen4 : le premier travail de la prochaine session est d'écrire
> `docs/CRITERES_QWEN4.md` avant toute nouvelle mesure. Les familles de contrôles ci-dessous (Q-I, Q-N, Q-G, Q-H) en sont l'ébauche.

## 1. Où on en est

**Le moteur ouvre le paquet Formic V2 et génère le même texte que PyTorch, mais le graphe Qwen4 tourne encore en Python.** Les produits
matrice-vecteur sont faits par le cœur natif sur le paquet compressé ; l'enchaînement des couches est celui de l'oracle NumPy. Ce
chemin est exact et sert de banc d'essai ; il n'est pas rapide (0,15 jeton/s sur le CPU du pod). Le graphe natif (CPU, puis CUDA,
puis Metal) reste à écrire : c'est lui qui donnera la vitesse.

| Brique | Fichier | État | Contrôle (mesuré le 5 décembre) |
|---|---|---|---|
| Lecteur de paquet | `formic/q4/pkg.py` | fait | le codec V7 du moteur relit 7 matrices et 6 petits tenseurs à l'identique du laboratoire (codes, pas, poids) |
| Oracle NumPy du graphe texte | `formic/q4/ref.py` | fait, sauf MTP et Vision | voir § 2 |
| Modèle Qwen4 dans le cœur C++ (configuration, couches, **chargeur**) | `native/q4.inc`, une ligne `#include "q4.inc"` dans `formic_core.cpp` | fait | Q-N1 : 20 894 matrices ouvertes, formes vérifiées, index construit en 39 s (22 Mo) ; Q-N2 : décodage natif = codec V7 sur 10 matrices ; Q-N3 : produit fusionné = `bf16(W x)` de référence à 99,98–100 % des valeurs (le reste : arrondis à un demi-ulp près) |
| Liaison Python, graphe avec linéaires natifs | `formic/q4/native.py` (`Q4Model`, `Q4Engine`) | fait | mêmes écarts à PyTorch que l'oracle ; chaîne complète sur 24 jetons en 16,5 s |
| Table PLE en largeur fixe | `formic/q4/ple_table.py` | fait (int8, 20,5 Go sur disque) | construite en 32 s ; lignes identiques à celles lues par PyTorch |
| Génération jeton par jeton (états par couche) | `Q4Ref.start / step / generate` | fait | Q-G1 : bloc = jeton par jeton, logits identiques au bit près (8 jetons) ; Q-G2 : **48 jetons gloutons sur 48 identiques à PyTorch** (invite de code de 96 jetons) |
| Émulation SIMD portable (référence du Mac ARM64) | `tools/q4_test_portable.py` | voir `results/moteur_q4_emulation_portable.json` | Q-H1 |
| Premiers blocs natifs du graphe : connexions hyper, réinjection, **MoE** (routeur, 8 experts, expert partagé) | `native/q4.inc` (`fm_q4_hc`, `fm_q4_inject`, `fm_q4_moe`) | fait (CPU) | identiques au bit près aux blocs Python sur linéaires natifs pour le MoE et la réinjection (couches 0, 3, 39) ; mélange des connexions hyper identique à 99,97–100 % ; mêmes écarts à PyTorch |
| Bloc natif **Gated DeltaNet** (30 couches sur 40), sur les briques du graphe Qwen3.5 du moteur (`gdn_conv_act`, `gdn_gates`, `gdn_head`), porte sigmoïde | `native/q4.inc` (`fm_q4_gdn`) | fait (CPU) | 98,7–99,7 % des valeurs identiques au bloc de l'oracle, même écart à PyTorch (0,42–0,57 %) ; jeton par jeton = bloc au bit près |
| Cache FV2 (`formic/q4/prepare.py`) | `<cache>/fv1/` | fait | **20 893 matrices sur 20 893 vérifiées ligne à ligne**, 13,501 Go (+2,30 % sur les 13,197 Go du paquet), aucun échec, 17 min sur le pod |
| **Reste du graphe natif CPU** : attention QSA et indexeur, couche PLE, états tenus par le cœur, `fm_q4_forward` | `native/q4.inc` (à compléter) | **non fait** | — |
| **Graphe GPU (CUDA), routage sur le GPU, un graphe CUDA par pas** | `native/q4_gpu.inc`, `q4_gpu_host.inc` | **non fait** | — |
| **Metal** (traduction `cu2msl` des nouveaux noyaux) | `native/metal/` | **non fait** | — |
| Bloc MTP (spéculation), Vision | — | **non fait** (références PyTorch du MTP produites) | — |
| API, CLI, serveur (`backend_q4.py`), gabarit de conversation et tokenizer de Qwen4 | — | **non fait** | — |

## 2. Validation de l'oracle contre PyTorch (mesuré)

Références : `LUMEN_Q1_V3.1/formic_v2/jobs/150_references_moteur.py` et `151_references_mtp.py` (graphe PyTorch de Transformers 5.26.0,
poids du paquet F14 relus depuis `coeur.tar`, BF16). Jeu complet : dossier `formic_v2_references_moteur/` (1,3 Go, à côté du paquet) ;
extrait dans `formic_v2/results/moteur_refs/`. Le graphe PyTorch n'est pas reproductible au bit près (ordre des sommes du produit BF16
sur GPU) et il est chaotique : son décodage avec cache et sa passe d'un bloc diffèrent déjà de plusieurs unités de logit. Le critère
entre oracle et PyTorch est donc une erreur relative ou une KL, jamais une identité ; l'identité bit à bit ne vaut qu'entre CPU, CUDA et
Metal du **même** moteur, comme pour F1 et Inkling.

| Contrôle | Résultat |
|---|---|
| Q-I1, couche par couche, chaque couche nourrie de son entrée de référence (40 couches, 24 positions) | erreur relative de l'état : médiane 0,62 %, de 0,16 % à 3,1 % ; experts routés identiques pour 94,7 % des jetons (quasi-égalités du 8ᵉ expert) |
| Blocs seuls (couches 0, 1, 3, 38, 39) | connexions hyper 0,1–0,2 % ; Gated DeltaNet 0,4–0,6 % ; attention QSA 0,6–0,7 % ; MoE 0,6 % quand les experts coïncident ; couche PLE 0,16 % (98 % des valeurs BF16 identiques) ; indices des n-grammes identiques |
| Mélangeur final et tête, depuis l'état final de référence | logits : erreur relative 0,17 % ; **même jeton que PyTorch sur 24 positions sur 24** |
| Q-I2, indexeur QSA à 2 600 jetons (couches 3 et 39) | sélection identique pour 99,9 % des requêtes (3 quasi-égalités sur 549 requêtes au-delà du budget de 2 048) ; sortie de l'attention à 0,3–0,4 % |
| Q-R1, chaîne complète jetons → logits (24 jetons de prose, les erreurs s'enchaînent) | oracle NumPy : même jeton sur 19 / 24, KL 0,031 ; linéaires natifs : 21 / 24, KL 0,020 ; l'état final est à 9,5 % de celui de PyTorch (bruit amplifié par 40 couches) |
| Q-G2, génération gloutonne avec états (invite de code, 96 jetons) | 48 jetons sur 48 identiques à PyTorch |
| Q-G2, invite d'agent avec outils (595 jetons) | tour d'appels d'outil bien formé de 54 jetons ; les 31 premiers jetons identiques à PyTorch (premier appel `read_file tests/test_parser.py`), puis un second appel différent (`search_code` au lieu de `list_directory`) : à ce pas PyTorch séparait les deux de 0,4 logit, et PyTorch lui-même donne un autre tour encore avec son décodage MTP |

## 2 bis. Noyaux CUDA du moteur sur Formic V2 (mesuré sur le pod, RTX PRO 6000 Blackwell ; pas une RTX 3090)

Le graphe GPU de Qwen4 n'existe pas. Ce qui a tourné : le placement générique du cœur met les 20 893 matrices en VRAM, et les blocs
natifs envoient alors chaque produit E8 au GPU par `run_linears` (le chemin « linéaires sur GPU » de R0 v2 : un lancement, une
synchronisation et un rapatriement par produit). Outil : `tools/q4_test_gpu.py`.

| Contrôle | Résultat |
|---|---|
| Q-C1, produit GPU = produit CPU au bit près (13 familles de matrices, T = 1 et T = 8) | **identique** en FV2, en FV2-K et en F1X4 |
| Placement FV2 seul | 14,67 Go résidents, 15 s ; somme des noyaux d'un jeton : **499,01 ms** |
| Experts en F1X4 (`--f1x4 only:mlp.experts`), reste en FV2 | 19,93 Go résidents (experts : 18,40 Go en F1X4 contre 12,0 Go en FV2), 49 s ; somme : 355,48 ms |
| Experts en F1X4 **et index FV2-K pour les 412 matrices denses** (104 Mo, construit en 8 s) | 20,04 Go résidents ; somme : **50,35 ms** |
| Q-C3, génération gloutonne avec ces produits sur GPU (invite de code, 96 jetons) | 24 jetons sur 24 identiques à PyTorch ; préremplissage 11,8 jetons/s, décodage **0,6 jeton/s** (CPU seul : 0,15) |

Temps de noyau par produit, un produit par lancement (`fm_gpu_bench_matrix`, T = 1) :

| Famille | Produits par jeton | FV2 seul (ms) | F1X4 experts + FV2-K (ms) | ms par jeton |
|---|---:|---:|---:|---:|
| experts gate_up (8 par couche) | 320 | 0,425 | 0,072 | 22,9 |
| experts down (8 par couche) | 320 | 0,113 | 0,019 | 6,1 |
| expert partagé gate / up | 80 | 0,507 | 0,044 | 3,5 |
| expert partagé down | 40 | 0,138 | 0,042 | 1,7 |
| DeltaNet in_proj_qkv | 30 | 0,533 | 0,056 | 1,7 |
| DeltaNet in_proj_z | 30 | 0,524 | 0,049 | 1,5 |
| DeltaNet out_proj | 30 | 1,049 | 0,050 | 1,5 |
| QSA q_proj | 10 | 0,526 | 0,066 | 0,7 |
| QSA k_proj / v_proj | 20 | 0,503 | 0,044 | 0,9 |
| QSA o_proj | 10 | 1,053 | 0,052 | 0,5 |
| connexion hyper down | 81 | 2,268 | 0,051 | 4,2 |
| connexion hyper up | 81 | 0,080 | 0,045 | 3,7 |
| tête lm_head | 1 | 1,625 | 1,670 | 1,7 |

Lecture :
* **Le décodage à 0,6 jeton/s ne mesure pas les noyaux** : ils ne comptent que pour 50 ms sur les 1 670 ms d'un jeton. Le reste est
  le Python du banc (attention QSA et couche PLE en NumPy, un aller-retour hôte par produit). Ce n'est pas la vitesse d'un graphe GPU.
* **50 ms de noyaux par jeton, un produit par lancement.** Dans un graphe GPU, les 8 experts d'une couche partent en un seul
  lancement (tables de tâches d'Inkling), comme `qkv` et `z` de DeltaNet : la part des experts (29 ms pour 640 lancements) tombe à
  l'ordre de 4 ms. **Projection**, non mesurée : 15 à 25 ms de noyaux par jeton sur cette carte avant fusion des petits noyaux.
* **F1X4 ne prend que les experts.** Les matrices denses de Formic V2 (4,8 à 6,8 bits par poids) font échouer sa construction
  (`F1X4 build failed … (code 3)` pour `lm_head`, `in_proj_qkv`, les connexions hyper) : le format a été réglé pour ~2,8 bits. Le
  format FX8 du moteur leur conviendrait, mais `fx8_eligible` ne l'accorde qu'aux matrices `mtp.*` : à ouvrir aux familles denses
  de Qwen4 (travail du graphe GPU). En attendant, FV2-K les rend rapides (connexion hyper `down` : 2,27 ms → 0,05 ms).
* **F1X4 gonfle les experts de 12,0 à 18,4 Go** (4,57 bits par poids en largeur fixe contre 2,91 dans le paquet). Tout en F1X4
  demande donc ~20 Go : une carte de 24 Go, pas 16 ni 12 Go, ni les ~16 Go utilisables d'un MacBook Air M3 24 Go. Sur ces machines
  il faudra un placement mixte (experts les plus utilisés en F1X4, les autres en FV2) ou un format fixe plus étroit (F1XV, −21 % mesuré
  sur Inkling, sans noyau à ce jour). **C'est le point à traiter en premier pour la vitesse sur Mac**, où le décodage FV2 est limité
  par le calcul.

## 3. Ce que le graphe Qwen4 réutilise du moteur, et ce qui est nouveau

| Pièce de Qwen4 | Dans le moteur aujourd'hui | Travail |
|---|---|---|
| Décodage E8, index de pages, FV2, F1X4, noyaux GEMV `fk` / `fx` / `fw`, NVRTC, backends CUDA et Metal | identiques (codec V7 inchangé) | aucun : `Q4Model` est un `Model` |
| Gated DeltaNet (30 couches : `in_proj_qkv`, `in_proj_z`, convolution de noyau 4, règle delta, `out_proj`) | graphe Qwen3.5 de F1 (`gdn_gates`, `gdn_head`, noyaux `g_gdn_conv` / `g_gdn_rec`), mêmes 16 têtes de clé et 32 de valeur | reprendre le code avec H = 2048 ; **la porte de la norme est une sigmoïde** (`output_gate_type`), F1 a `silu` codé en dur ; `in_proj_a` / `in_proj_b` sont ici des tenseurs BF16 bruts (produit dense), pas des matrices E8 |
| MoE : routeur, 8 experts sur 256, une matrice `[gate ; up]` et une `down` par expert | Inkling (routage sur le GPU, tables de tâches lues par `fx_body` / `fk_body` non modifiés, hybride, regroupement par expert) | adapter les dimensions (256 experts, 512) ; ajouter l'expert partagé et sa porte ; **les contributions s'ajoutent en BF16 dans l'ordre croissant des experts** (ordre à respecter sur CPU et GPU) |
| Attention QSA (10 couches) : 16 têtes de requête, 2 têtes clé-valeur, RoPE sur 64 dimensions sur 256, normes RMS des requêtes et des clés, porte de sortie portée par `q_proj` | attention de F1 (RoPE, KV en BF16) et attention par blocs d'Inkling | nouveau noyau, sur le patron des blocs de 128 clés d'Inkling |
| Indexeur QSA : au-delà de 2 048 jetons, chaque requête ne lit que les 512 meilleurs groupes de 4 jetons, plus les 3 derniers jetons au plus | rien | nouveau : clés de groupe (moyenne de 4, norme, RoPE du premier jeton du groupe), score, sélection des 512 meilleurs sur le GPU ; **fixer la règle des égalités** (l'oracle prend l'indice le plus bas ; `topk` de PyTorch ne la fixe pas) |
| 4 flux résiduels et connexions hyper (81 connexions : norme par flux, 8192 → 256 → 8192, sigmoïde, moyenne pondérée, réinjection `2·sigmoïde`) | rien | nouveau : deux GEMV E8 et de petits noyaux élément par élément par connexion ; à fusionner (voir § 5) |
| Table PLE (16 lignes de 128 par jeton, hachage des bigrammes et trigrammes, porte par flux, convolution dilatée) | rien | lecture côté hôte faite (`ple_table.py`) ; couche PLE à écrire en natif (une seule couche du modèle) |
| Bloc MTP (une couche QSA + MoE avec connexions hyper, `fc_embedding`, `fc_hidden`) | spéculation MTP de F1, vérification exacte d'Inkling | nouveau graphe du bloc ; la vérification et le commit suivent le modèle existant |
| Vision (27 blocs, 5 bits) | tours de F1 et d'Inkling | après le texte |

## 4. Ordre de travail proposé

1. **Critères** : écrire `docs/CRITERES_QWEN4.md` (identités CPU / GPU / Metal, écarts à l'oracle, critères de vitesse), avant toute mesure.
2. **Graphe natif CPU** dans `native/q4.inc` (connexions hyper, MoE et Gated DeltaNet faits) : attention QSA, couche PLE, puis
   `fm_q4_state_new`, `fm_q4_forward`, `fm_q4_forward_greedy`. Chaque opération suit
   l'oracle, avec `dot_f32`, `sumsq32` et les exponentielles portables de `fm_math.h` (ordre des sommes fixé une fois pour le CPU et le
   GPU). Contrôles : natif = `Q4Engine` à l'écart de bruit près, jeton par jeton = préremplissage au bit près, AVX2 = émulation scalaire.
3. **Cache** : les vues FV2 sont faites et vérifiées (`formic/q4/prepare.py`) ; restent l'index FV2-K et les comptes d'usage des
   experts pour le placement hybride (ceux de la passe LUMEN sont déjà dans `formic_v2/results/pass_F14.json`). En FV2 les poids
   occupent 13,5 Go : ils tiennent sur une carte de 16 Go, pas de 12 Go (hybride).
4. **Graphe GPU** (`native/q4_gpu.inc`) : tout le graphe en VRAM, routage sur le GPU, un graphe CUDA par pas, argmax sur le GPU.
   Contrat : logits GPU = logits CPU au bit près. Placements F1X4, FV2, hybride.
5. **Vitesse** (§ 5), d'abord sur une carte NVIDIA, chaque option exacte et désactivée tant qu'elle n'est pas mesurée.
6. **Metal** : repasser `cu2msl` sur les nouveaux noyaux (`PATCHES` à compléter), identités Metal = CPU, puis mesures sur le MacBook
   Air M3 à pleine horloge (méthode du journal MB.14). **Rien de ce portage n'a tourné sur un Mac.**
7. **MTP**, puis API / CLI / serveur (`backend_q4.py`, gabarit et tokenizer de Qwen4), puis Vision.

## 5. Vitesse : cibles et leviers (projections, rien n'est mesuré pour Qwen4)

Cibles fixées par l'opérateur : faire mieux que V1 et V1.5 sur les machines où ils ont été mesurés.

| Machine | V1 | V1.5 | Formic V2, projection de la grille (centrale / avec MTP / fourchette) |
|---|---:|---:|---|
| RTX 3090 24 Go | 64 jetons/s | 68 jetons/s | 58 / 72 / 46 à 148 |
| RTX 3060 Ti 8 Go | 27 jetons/s | — | hybride : 27 / — / 15 à 35 |
| MacBook Air M3 24 Go | 9,6 jetons/s | 17 jetons/s | 14 / 18 / 12 à 33 |

Ces projections viennent du modèle de la grille (`formic_v2/results/vitesse.json`), calé sur les vitesses mesurées de V1 et V1.5 : le
coût dominant n'est pas la lecture mémoire mais le nombre de lancements de noyaux par jeton (environ 1 280 pour Qwen4 sans fusion,
contre 1 100 pour V1.5). Formic V2 lit moins de poids par jeton que V1.5 (3,3 milliards contre 4,5), donc le gain viendra des fusions :

1. **Connexions hyper** : norme, `down`, `silu`, `up`, sigmoïde, moyenne et poids d'injection en un ou deux noyaux par connexion
   (elles pèsent 81 × 2 GEMV et une dizaine de petits noyaux par jeton sans fusion).
2. **MoE** : routeur, top-8 et table des tâches en un bloc ; `gate_up` puis `down` de chaque expert enchaînés ; expert partagé dans la
   même passe (patrons `FORMIC_INK_ROUTE`, `FORMIC_INK_GROUP`).
3. **Gated DeltaNet** : convolution, portes, règle delta et norme portée en un noyau par couche (30 couches).
4. **Spéculation MTP** : 85,3 % d'acceptation mesurés en Python avec ce cœur (1,85 jeton par passe) ; le gain réel dépend du coût
   d'une passe de vérification de 2 jetons.
5. **Tête** : argmax ou sélection sur le GPU, tête élaguée exacte en vérification (comme F1).
6. **Mac** : mêmes fusions, plus les variantes Metal existantes (`FMM_FW`, `FMM_SMALL`, lectures sans préchargement pour les petites
   unités) ; les experts de Qwen4 (1024 × 2048 et 2048 × 512) sont de petites unités.

## 6. Lancer ce qui existe

```bash
# dans formic_runtime/, après avoir déposé les fichiers de formic_v2/moteur_q4/ aux mêmes chemins et ajouté la ligne #include "q4.inc"
FORMIC_BUILD_DIR=build_q4 sh native/build.sh                      # ou native/build_mac.sh sur le Mac
export FORMIC_NATIVE_LIB=$PWD/build_q4/libformic_core.so
P=<paquet>/coeur ; C=<paquet>/annexes/modele/config.json ; R=<références>
python -B tools/q4_test_native.py   --pkg $P --config $C --cache cache/q4                      # Q-N1..N3
python -B tools/q4_test_oracle.py   --pkg $P --config $C --ref $R/prose96.npz --n 24 --layers 0,1,3,38,39 --head [--engine --cache cache/q4]
python -B tools/q4_test_qsa_long.py --pkg $P --config $C --ref $R/long2600.npz                 # indexeur QSA
python -B tools/q4_test_e2e.py      --pkg $P --config $C --ref $R/prose96.npz --n 24 [--engine --cache cache/q4]
python -B tools/q4_generate.py      --pkg $P --ple <paquet>/table_ple_4bits --config $C --cache cache/q4 --ref $R/code96.npz --new 48
```

`formic/oracle_v7.py` compile le codec V7 au premier import ; le fichier `_fe8c_*.so` de l'archive est une bibliothèque macOS, à
écarter sur Linux pour que le codec se recompile.

## 7. Limites de ce qui est fait

* Le chemin actuel recalcule en Python tout ce qui n'est pas un linéaire E8 ; sa vitesse (0,15 jeton/s en décodage sur 128 cœurs)
  ne dit rien de celle de Formic V2.
* Sur GPU, seuls les produits matriciels ont tourné pour Qwen4 (§ 2 bis) : il n'y a ni graphe GPU, ni états en VRAM, ni graphe CUDA.
  Aucune vitesse de Formic V2 dans un moteur complet n'est donc mesurée. Aucun essai sur Mac.
* La table PLE en largeur fixe occupe 20,5 Go sur disque (int8) ; une variante à 4 bits avec échappements ramènerait ~10 Go.
* L'oracle ne couvre ni le bloc MTP ni la Vision ; il ne traite qu'une séquence à la fois, sans remplissage.
* Références PyTorch : 4 séquences (96, 96, 595 et 2 600 jetons). Aucune au-delà de 2 600 jetons.
