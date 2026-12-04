# Formic V2 — Adapter la recette LUMEN à Qwen4-35B-A3B, puis proposer la taille cible

**Mandat d'exécution — 4 décembre 2026.** Destinataire : l'agent de codage qui travaille sur le pod GPU (RunPod, 1 × RTX PRO 6000
96 Go). Rédigé sur la machine Windows de l'opérateur ; **rien n'a encore tourné sur ce modèle**.

> Vocabulaire obligatoire dans tout ce que tu écris : **mesuré** (par toi, fichiers bruts dans `results/`), **publié** (par un tiers,
> non reproduit), **estimé** (calcul ou modèle de ta part), **non testé**. KL et accord top-1 ne sont **pas** des pourcentages de
> capacités. Documentation en **français**.

---

## 0. Mission en une page

**But.** Préparer **Formic V2**, la version quantifiée LUMEN de `Qwen/Qwen4-35B-A3B` (sorti le 4 décembre 2026, Apache-2.0). Ce mandat
couvre quatre phases et **s'arrête avant la production du paquet final** :

1. **Installer** le dépôt LUMEN et télécharger le modèle BF16 officiel (§ 3).
2. **Analyser** l'architecture de Qwen4 au regard de la recette LUMEN : ce qui se transpose tel quel, ce qui doit être adapté, et où
   se trouvent les gains de KL possibles (§ 4).
3. **Écrire le plan** d'adaptation, puis **mesurer** les variantes qu'il retient pour arrêter la **recette Formic V2** (§ 5, § 6).
4. **Mesurer la courbe KL / taille** de cette recette et **estimer la vitesse d'inférence** sur du matériel accessible, puis livrer une
   **grille de décision** « taille → KL → vitesse par machine » pour que l'opérateur choisisse la taille cible (§ 7, § 8).

**Ce qu'on garde.** La recette LUMEN **dans son ensemble** : réseau E8 à codes doublés, un pas FP16 par ligne = multiplicateur × RMS de la
ligne, LDLQ par blocs de 8 colonnes (7 candidats, amortissement 1 %), objectif local symétrique sur les entrées de l'élève couche par
couche, Gram par expert pour les MoE, codec FE8, aucun apprentissage. **On ne réécrit pas une nouvelle recette** : on cherche ce qu'il
faut modifier un peu, et ce qui peut encore être amélioré **pour ce modèle précis**.

**Ce que veut l'opérateur, dans l'ordre.**
1. **La KL agentique la plus basse possible : c'est l'objectif numéro un de ce mandat** (§ 2 bis). Sur presque tous les domaines, la recette
   LUMEN donne déjà de très bons résultats, meilleurs que les quantifications concurrentes. **C'est sur la partie agentique qu'elle perd** :
   Formic V1.5 a une KL agentique supérieure de 23 % à celle d'UD-IQ2_XXS sur le jeu scellé, alors qu'elle gagne de 15 à 60 % sur tous les
   autres domaines. Pour Formic V2, il faut **absolument** la meilleure KL agentique possible.
2. Une KL globale la plus basse possible, sans sacrifier les autres domaines pour l'agentique.
3. Une excellente vitesse d'inférence sur des machines accessibles : cartes de **12 Go** et **16 Go**, **MacBook Air M3 24 Go**, et au-delà
   RTX 3090.
4. Faire mieux que les versions précédentes (tableau § 1.3).

**Livrables.**
1. `formic_v2/ANALYSE_ARCHITECTURE_QWEN4.md` : l'analyse (§ 4), avec les mesures qui l'appuient.
2. `formic_v2/PLAN_ADAPTATION_LUMEN_V2.md` : le plan (§ 5).
3. `formic_v2/RECETTE_LUMEN_FORMIC_V2.md` : la recette retenue, au format de `formic_v7/RECETTE_LUMEN_V7_EXP.md`.
4. `formic_v2/GRILLE_TAILLE_KL_VITESSE.md` : la grille de décision (§ 8), avec le modèle de vitesse et toutes ses hypothèses.
5. `formic_v2/RAPPORT_FORMIC_V2_PHASE1.md` : le rapport de campagne, au format de `formic_inkling/RAPPORT_INKLING_F1.md`.
6. `formic_v2/results/` : tous les JSON bruts, l'environnement, les verrous de sélection.
7. Le code dans `formic_v2/{lab,jobs,data,codec}` : versions **dérivées et identifiées** des fichiers de `formic_inkling/` et `formic_v7/`.

**Interdits.**
- Tout apprentissage : codes, échelles, distillation, LoRA. Si tu penses qu'une forme de réglage par KL vaut la peine (§ 4.6), tu la
  **décris et la chiffres dans le plan**, tu ne l'exécutes pas.
- Modifier les fichiers des campagnes précédentes (`formic_arch/`, `formic_v7/`, `formic_inkling/`, `lumen_ref/`, `results/`). Tu copies,
  puis tu dérives dans `formic_v2/`.
- Lire la moitié de confirmation avant le gel de la sélection.
- Changer de checkpoint, de révision ou de type de professeur sans le dire.
- Pousser quoi que ce soit hors du pod (Git compris) sans instruction de l'opérateur. Aucune information personnelle dans une requête externe.
- Télécharger autre chose que le modèle BF16 officiel et les jeux de données de calibration / évaluation sans demander (voir § 3.4).

---

## 0 bis. Budget du pod : à surveiller en permanence

- **Le pod coûte 2,72 $ par heure** (RTX PRO 6000, Secure Cloud), facturé à la seconde tant qu'il tourne, que le GPU travaille ou non.
  Le volume réseau est facturé en plus, par mois (~17 $ pour 250 Go : négligeable à l'heure, mais il vient du même crédit).
- **Crédit disponible au départ : 40 $**, soit environ **14,7 heures de pod**. L'opérateur peut en ajouter si nécessaire, mais **ne compte pas
  dessus** : c'est lui qui décide, et il doit le décider **avant** que le crédit tombe à zéro.
- **Pourquoi c'est critique** : si le crédit tombe à 0, le pod s'arrête, et tout ce qui n'a pas été **enregistré et exporté** hors du pod est
  perdu. Cela n'arrivera pas si tu suis les règles ci-dessous.

### Ce que tu fais
1. **Au tout début**, note l'heure (`date -u`) dans `results/budget_pod.json` avec le tarif (2,72 $/h), le crédit initial (40 $) et les
   éventuels ajouts déclarés par l'opérateur.
2. **Avant chaque étape et à la fin de chaque job**, recalcule : heures écoulées depuis le départ (`date -u`), dépense estimée (= heures × 2,72 $),
   **crédit restant estimé** (= crédit déclaré − dépense). Écris la ligne dans `results/budget_pod.json` et **dis-la à l'opérateur** en une
   phrase (« 3 h 10 écoulées, ~8,6 $ dépensés, ~31,4 $ restants »). Le temps du téléchargement et de l'installation compte.
3. **Planifie en heures.** Le plan (§ 5) porte un **budget d'heures de pod par étape** dont la somme tient dans le crédit disponible, avec
   une marge. Mets les étapes qui servent le plus l'objectif numéro un (la **KL agentique**, § 2 bis) **en premier**. Ne lance jamais un job
   dont la durée estimée dépasse le crédit restant moins 5 $.
4. **Ne laisse pas le GPU inactif.** Prépare le code, les jeux de données et les plans **pendant** que les jobs longs tournent, pas entre eux.
   Si tu n'as plus de travail GPU à lancer et que tu attends l'opérateur, **dis-lui qu'il peut arrêter le pod** (le volume garde tout).
5. **Sauvegarde au fil de l'eau.** Tout résultat, rapport, JSON, verrou, manifeste, code dérivé et recette partielle s'écrit **sur le volume**
   (`/workspace`, pas sur le disque temporaire du conteneur) dès qu'il existe. Les jobs longs écrivent des **points de reprise** pour
   qu'un arrêt du pod ne coûte pas toute la passe. À chaque étape terminée, dis à l'opérateur **quels fichiers il peut télécharger**.
   Tu ne pousses rien sur Git sans son instruction (§ 0).
6. **Seuil d'alerte à ~5 $ de crédit restant** : arrête de lancer de nouveaux jobs longs, **préviens l'opérateur** et propose-lui le choix :
   (a) **on s'arrête bientôt** : tu finis ce qui est en cours, tu écris les livrables avec ce qui est mesuré (en disant ce qui ne l'est pas),
   (b) **il ajoute du crédit** : tu dis combien d'heures de plus et ce qu'elles permettent de mesurer. Attends sa réponse.
7. **Dans les deux cas, prépare l'export** : une archive de tout ce qui compte (rapports, grille, recette, `results/`, code de `formic_v2/`,
   manifestes), **sans** le modèle BF16 ni les paquets lourds sauf si l'opérateur les demande, avec son SHA-256, et dis-lui comment la récupérer
   (téléchargement depuis le pod) **avant** que le crédit soit épuisé.

---

## 1. Ce qu'il faut savoir avant de commencer

### 1.1 Le modèle (publié, à vérifier toi-même dès l'étape C0)

Sources lues par l'opérateur le 4 décembre : le billet Hugging Face « Welcome Qwen 4 », la recette vLLM `Qwen/Qwen4-35B-A3B`, le guide
Unsloth. **La fiche officielle du modèle et le fichier `config.json` n'ont pas été lus** : ce sont eux qui font foi, vérifie tout.

| Élément | Valeur publiée (à vérifier) |
|---|---|
| Dépôts | `Qwen/Qwen4-35B-A3B` (BF16), `Qwen/Qwen4-35B-A3B-FP8` ; Apache-2.0 |
| Paramètres | ~35 Mds « principaux », ~3,8 Mds actifs par jeton, **+ ~20,5 Mds dans une table d'embeddings n-gram par couche (PLE)**, soit ~56 Mds au total (le billet affiche aussi 57 Mds). Bloc MTP ~2 Mds |
| Texte | 40 couches = 10 blocs de 4 : **3 couches Gated DeltaNet + 1 couche Qwen Sparse Attention (QSA)**, chacune suivie d'un MoE |
| Flux résiduels | chaque jeton porte **quatre copies de son embedding de 2048** (quatre flux résiduels), mélangées par des portes apprises avant chaque bloc attention ou MoE |
| QSA | un indexeur groupe les clés par 4, choisit jusqu'à 512 groupes par requête ; l'attention lit ≤ 2048 jetons choisis + 3 en fin |
| MoE | 256 experts routés, 8 actifs + 1 expert partagé ; taille intermédiaire d'un expert : 512 (d'après une source) |
| PLE | dans la **deuxième couche** ; chaque jeton lit **16 lignes** (8 pour les 2 derniers jetons, 8 pour les 3 derniers), jointes, passées par une porte dans chaque flux, puis une convolution courte. 41 Go en BF16 ; vLLM la garde en **RAM de l'hôte** par défaut, Unsloth sur SSD ou en RAM |
| Vocabulaire | 248 320 (d'après une source) |
| Vision | ViT (27 blocs d'après une source), patchs 16 × 16, fusion 2 × 2 ; vidéo à 2 images/s |
| Contexte | 1 048 576 jetons natifs |
| Mémoire publiée | poids en VRAM **72,7 Go (BF16)** / 39,7 Go (FP8) ; table PLE en RAM 41 Go (BF16) / 20,5 Go (FP8) |
| Raisonnement | `reasoning_effort` : `xhigh`, `high` (défaut), `low`, `none`/`off` ; échantillonnage conseillé : avec pensée t 1,0 / top-p 0,95 / top-k 20 ; sans pensée t 0,7 / top-p 0,8 / top-k 20 / presence 1,5 |
| Concurrents publiés | GGUF Unsloth (tailles **avec** la table PLE) : UD-IQ2_XXS 23,4 Go, UD-Q2_K_XL 27,7 Go, UD-IQ3_XXS 28,7 Go, UD-IQ4_XS 32,0 Go, UD-Q4_K_XL 36,2 Go… ; table PLE seule : BF16 40,96 Go, Q8_0 21,76 Go, Q5_1 15,36 Go, IQ4_NL 11,52 Go ; « ~30 % d'un 4 bits est la table PLE ». Ce sont des chiffres **publiés** : ils servent de repère, pas de point de comparaison direct |

### 1.2 La recette LUMEN et son histoire (à lire avant toute action)

1. `formic_v7/RECETTE_LUMEN_V7_EXP.md` et `formic_v7/RAPPORT_V7.md` : recette **F1** (Formic V1, Qwen3.8-27B dense). Multiplicateur
   uniforme 0,598541, calibration `cal` + `cal2` (409 600 jetons), 9,974 Go. **Pic mémoire de la passe : 76,9 Gio sur 80** pour un modèle
   de 54 Go en BF16, soit ~23 Go au-dessus des poids.
2. `formic_inkling/RECETTE_LUMEN_INKLING.md`, `formic_inkling/RAPPORT_INKLING_F1.md` : recette **Formic V1.5** (Inkling 2 Mini, MoE
   128 × 8). Changements : Gram **par expert** (seuil de couverture n_min = 4 × dimension d'entrée, sinon E8 au plus proche), passes du
   vrai graphe Transformers par **groupes de couches** avec arrêt anticipé, **multiplicateurs séparés experts / attention + `embed`**
   (variante **V4** : 0,787197 / 0,393599 ; `unembed` ajusté au budget), calibration de 1 179 648 jetons dont 35 % conversations + outils
   + raisonnement rendus avec le gabarit du modèle. Résultat confirmé sur jeu scellé : KL 0,0584 contre 0,0779 pour UD-IQ2_XXS à octets
   texte égaux (−25 %).
3. `formic_inkling/PLAN_AMELIORATION_AGENTIQUE.md` : **lecture obligatoire**. Le domaine agentique est le seul où V1.5 restait derrière.
   Le diagnostic par segment montre que V1.5 est 2 à 3 fois plus fidèle sur **ce que le modèle écrit lui-même** (réponses, raisonnement,
   appels d'outil), et que l'écart défavorable vient de jetons que le modèle **lit** mais ne génère jamais (réponses d'outil ~70 % de
   l'excès, message système, déclarations JSON, jetons spéciaux).
4. Ce qui a échoué avant (`RECETTE_LUMEN_V7_EXP.md` § 3) : allocation transplantée d'Arki05 (+8 % / +18 %), modèle Fisher × pivots LDL
   non prédictif, pondération Fisher des pas par ligne (+12 à +20 %). Ne recommence pas ces méthodes telles quelles ; si tu reprends
   l'idée d'allocation, c'est avec une méthode **mesurée** différente (§ 4.6).
5. `DOSSIER_REFLEXION_V8/00_JOURNAL_COMPTE_RENDU_SESSIONS.md` : historique, règles de méthode.

### 1.3 Les performances à battre (vitesse)

Chiffres **fournis par l'opérateur** (le runtime Formic est en C++/CUDA, et Metal pour le Mac ; les mesures 3090 de V1 et V1.5 sont dans
`formic_runtime/`, les autres ne sont pas archivées dans ce dépôt) :

| Machine | Formic V1 (dense 27B, 9,97 Go) | Formic V1.5 (MoE, 8,86 Go) |
|---|---:|---:|
| RTX 3090 24 Go | 64 jetons/s | 68 jetons/s |
| RTX 3060 Ti 8 Go | 27 jetons/s | — |
| MacBook Air M3 24 Go | 9,6 jetons/s | 17 jetons/s |

Formic V2 doit faire **mieux** sur ces machines, et tourner sur des cartes de 12 et 16 Go, avec une KL la plus basse possible.

---

## 2. Règles de méthode (inchangées, obligatoires)

- `python -B` partout. Graines fixées et consignées.
- Ensembles **disjoints** (aucun `source_id` partagé) : calibration / sélection (dev) / confirmation (scellée) / long contexte.
  Les résultats de confirmation s'écrivent dans des fichiers scellés et ne s'affichent jamais avant le gel ; les finalistes sont gelés par
  `results/selection.lock.json` **avant** la lecture de la confirmation. Les choix se font sur la sélection, jamais sur la confirmation.
- Le contrôle équitable est la passe **E8-LDLQ complète** ; l'arrondi simple ne sert qu'au criblage.
- Toutes les variantes comparées visent le **même budget total d'octets** (pas, en-têtes, tables comprises) ; rapporte l'écart réel.
- Les octets sont ceux des **fichiers réels** du codec FE8, pas un coût idéal.
- Toute transformation exacte est vérifiée numériquement **en BF16** avant de quantifier.
- Une KL se rapporte avec son intervalle de confiance (bootstrap par document ou par fenêtre, comme dans les campagnes précédentes) et par
  domaine. Un écart dans l'intervalle se dit « non significatif ».
- Les manifestes SHA-256 prouvent l'identité des fichiers, pas leur justesse.

---

## 2 bis. Priorité absolue : la KL agentique

### Pourquoi
La recette LUMEN gagne partout sauf en agentique. Le diagnostic de V1.5 (`formic_inkling/PLAN_AMELIORATION_AGENTIQUE.md`, `results/diag_agentic.json`)
montre où : sur ce que le modèle **écrit** (réponses, raisonnement, appels d'outil), V1.5 est 2 à 3 fois plus fidèle que le concurrent ; sur
ce que le modèle **lit** dans une session d'agent (réponses d'outil : ~70 % de l'excès ; message système ; déclarations d'outils JSON ; jetons
spéciaux), il est moins bon. Or un agent lit beaucoup de réponses d'outil : une mauvaise lecture d'un résultat d'outil dégrade toute la
suite de la session. Tout ton travail doit viser à corriger ce point sur Qwen4, sans perdre l'avance sur le reste.

### Ce qui est obligatoire
1. **Mesurer l'agentique sérieusement.** Le jeu scellé de V1.5 n'avait que 6 fenêtres agentiques : beaucoup trop peu pour décider. Construis
   des jeux agentiques de sélection et de confirmation **d'au moins 60 fenêtres chacun**, disjoints, de sources variées : appels de fonctions
   simples et multiples, sessions à plusieurs tours avec **réponses d'outil longues** (JSON, résultats de recherche, sorties de commandes,
   fichiers), agents de code, outils déclarés en grand nombre, raisonnement entrelacé avec les outils, contexte long (8 k à 32 k jetons).
   Rends-les avec le **gabarit de conversation et d'outils de Qwen4**, avec et sans pensée.
2. **Deux sortes de traces** : des conversations existantes, et des **sessions générées par le modèle BF16 lui-même** (il écrit ses réponses,
   son raisonnement et ses appels ; les réponses d'outil viennent des données ou d'outils simulés). Rapporte la KL sur les deux.
3. **KL par segment** pour chaque mesure agentique : texte du modèle, raisonnement, appels d'outil, texte de l'utilisateur, déclarations
   d'outils, **réponses d'outil**, message système, jetons spéciaux, avec le nombre de positions de chaque segment.
4. **Règle de décision** (à recopier dans le plan et dans `results/criteres.json` **avant** la première mesure de variante) : le critère
   principal de sélection est la **KL agentique** sur la sélection ; une variante n'est retenue que si elle baisse la KL agentique au-delà de
   l'intervalle de confiance **et** ne dégrade pas la KL globale au-delà de son intervalle. En cas d'égalité sur l'agentique, la KL globale
   départage. Rapporte aussi, pour information, la KL agentique restreinte aux jetons que le modèle écrit.
5. **Vérification de comportement (en plus de la KL)** : sur 200 tâches d'appel d'outil au moins, en glouton, le taux d'appels **valides**
   (JSON qui se parse, outil et arguments attendus) du quantifié contre le BF16. Ce n'est pas un pourcentage de capacité : c'est une
   vérification que la KL ne cache pas une régression de format.
6. **Diagnostic dès le témoin** (§ 6.1) : où se perd la KL agentique sur Qwen4 (par segment et par famille de tenseurs, § 4.4) ? Ne suppose pas
   que c'est comme sur Inkling : l'architecture est différente (quatre flux résiduels, attention creuse, table PLE, 256 petits experts).

### Leviers à examiner en priorité pour l'agentique (non testés)
- **Calibration** : part agentique plus forte (V1.5 : 35 % conversations + outils + raisonnement), **réponses d'outil longues et variées**,
  déclarations d'outils, messages système, sessions longues ; traces générées par le BF16 ; tout rendu avec le gabarit exact de Qwen4.
- **Pondération de la calibration** vers les segments qui perdent (sans apprentissage : poids des lignes dans le Gram).
- **Multiplicateurs par famille** et **allocation par sensibilité mesurée sur la KL agentique** : quelles familles (experts, expert partagé,
  QSA et son indexeur, DeltaNet, tête, `embed`, PLE) pèsent sur les segments agentiques ?
- **Experts** : les jetons de réponses d'outil (JSON, code, chiffres) activent peut-être des experts peu vus en calibration générale ;
  mesure la couverture de ces experts par la calibration et le seuil n_min.
- **Jetons spéciaux et vocabulaire** : sur V1.5, remettre l'attention et le vocabulaire du professeur faisait passer la KL des jetons spéciaux
  de 0,198 à 0,124 : vérifie la tête et `embed` sur ces lignes (débit plus haut pour les lignes des jetons de rôle et d'outil).
- **Attention creuse (QSA)** : dans une longue session, l'indexeur choisit quels jetons relire ; une erreur sur l'indexeur peut faire
  « perdre de vue » une réponse d'outil. Mesure la KL agentique en quantifiant l'indexeur seul.

La grille finale (§ 8) donne la KL agentique **en colonne principale**, à côté de la KL globale.

---

## 3. Phase C0 — Installation

### 3.1 Le pod

1 × **RTX PRO 6000 (96 Go, Blackwell)**, volume réseau de **250 Go** monté sur `/workspace`, RAM de l'hôte à **vérifier** (il faut ≥ 128 Go :
la table PLE seule pèse 41 Go en BF16). Consigne dans `results/env.json` : GPU, pilote, version CUDA, RAM, disque libre, versions de Python,
PyTorch, Transformers, `safetensors`, et la révision exacte (hash) du dépôt du modèle.

- **Blackwell** : il faut PyTorch construit pour CUDA **12.8 ou plus** (`sm_120`). Vérifie avec un petit produit de matrices BF16 avant toute
  autre chose.
- **Disque** : 250 Go, dont ~115 Go pour le BF16 (estimé). Ne garde **qu'un** exemplaire du modèle (pas de double copie dans le cache
  Hugging Face : télécharge directement dans `/workspace/models/qwen4-35b-a3b` avec `local_dir`). Un seul paquet candidat complet à la fois
  sur le disque ; les autres, tu les résumes (manifeste + JSON) et tu les supprimes après mesure, en le consignant.
- **Mémoire GPU** : sur F1, la passe a culminé à ~23 Go au-dessus des poids. Ici 72,7 Go de poids sur 96 Go : **une passe qui garde tout le
  modèle en VRAM risque de saturer**. Conçois la passe pour qu'elle tienne : modèle BF16 en **RAM de l'hôte** et couches (ou groupes de
  couches) montées sur le GPU à tour de rôle, états cachés de calibration conservés entre les groupes, table PLE jamais sur le GPU, lots de
  calibration plus petits. Mesure le pic (`torch.cuda.max_memory_allocated`) de chaque job et consigne-le.

### 3.2 Le dépôt

```bash
cd /workspace && git clone https://github.com/YnsELY/LUMEN_Q1_V3.1.git && cd LUMEN_Q1_V3.1
git checkout formic-inkling          # contient formic_v7 (V1) et formic_inkling (V1.5)
git checkout -b formic-v2            # ta branche de travail (rien n'est poussé sans instruction)
python -B tools/check_release.py     # intégrité du paquet de référence CPU
```

L'authentification GitHub est fournie par l'opérateur ; ne l'écris dans aucun fichier.
Crée `formic_v2/` en **copiant** ce qui te sert de `formic_inkling/` (lab, jobs, data, codec) et de `formic_v7/codec/`, puis dérive.
Garde dans chaque fichier dérivé une ligne d'en-tête qui dit de quel fichier il vient.

### 3.3 Le modèle

- Télécharge `Qwen/Qwen4-35B-A3B` (BF16) dans `/workspace/models/qwen4-35b-a3b`. Consigne la révision et la taille de chaque fichier.
- **Code distant** : la recette vLLM utilise `--trust-remote-code`. **Lis** tout fichier `.py` du dépôt du modèle avant de l'exécuter, et
  consigne lequel tu utilises. Préfère une version de Transformers qui contient l'architecture nativement ; note la version exacte. Si rien
  ne la contient et que le code distant fait autre chose que définir le modèle, **arrête-toi et rends compte**.
- Vérifie que tu reproduis le modèle : génère quelques réponses (avec et sans pensée, un appel d'outil, une image) et compare-les à ce
  que décrit la fiche. Mesure la mémoire réelle des poids, de la table PLE, du MTP et de la Vision.

### 3.4 Téléchargements

Autorisés par ce mandat : le dépôt BF16 officiel, et les jeux de données publics de calibration et d'évaluation déjà utilisés par les
campagnes précédentes (`formic_arch/data/`, `formic_v7/data/`, `formic_inkling/data/`). **Demande à l'opérateur avant** : le checkpoint FP8,
tout GGUF concurrent (nom, source, taille), toute autre donnée de plus de 5 Go.

---

## 4. Phase A — Analyse de l'architecture (livrable `ANALYSE_ARCHITECTURE_QWEN4.md`)

Pour chaque point : ce que dit le code du modèle (avec le nom des modules), ce que tu as **mesuré**, la conséquence pour LUMEN.

### 4.1 Inventaire des tenseurs
Toutes les matrices et petits tenseurs, leur forme, leur nombre de paramètres, leur part en octets dans : (a) le cœur exécuté à chaque
jeton (attention, DeltaNet, experts **actifs**, expert partagé, tête), (b) les experts inactifs, (c) la table PLE, (d) le MTP, (e) la Vision,
(f) les petits tenseurs. Sépare clairement ce qui doit être **en VRAM** pendant l'inférence, ce qui peut rester en **RAM / SSD** (PLE), et
ce qui n'est lu qu'**une fois par requête** (Vision). Calcule les **octets lus par jeton généré** (estimés) pour plusieurs débits.

### 4.2 Ce qui se transpose sans changement
Projections de DeltaNet (comme F1 : même Gram pour les projections d'entrée du mélangeur), projections d'attention, experts (comme V1.5 :
Gram par expert), `embed`, `lm_head` (LDLQ sur le Gram des états finaux de l'élève). Dis-le explicitement pour chacun, et vérifie-le.

### 4.3 Ce qui est nouveau et doit être adapté
- **Quatre flux résiduels et leurs portes** : quelles entrées voient les linéaires ? Où capturer le Gram (l'entrée réelle de chaque
  linéaire, après mélange des flux) ? Les portes elles-mêmes : petits tenseurs à garder bit à bit, ou matrices à quantifier ?
- **QSA** : l'indexeur (et sa précision publiée en FP8 pour le cache) ; ses projections sont-elles sensibles ? Une erreur sur l'indexeur
  change les jetons choisis (effet discret) : mesure-le à part.
- **Gated DeltaNet** : mêmes points que F1 (projections, convolutions, `A_log`, `dt_bias`, normes) ; 30 couches sur 40.
- **MoE à 256 experts de petite taille** : couverture de calibration par expert (8 + 1 sur 256 actifs : combien de jetons voit chaque
  expert ?), seuil n_min, experts rarement routés, **expert partagé** (vu par tous les jetons : à traiter comme une matrice dense).
  Routeurs : bit à bit, comme V1.5.
- **Table PLE (20,5 Mds de paramètres)** : c'est **la plus grosse pièce du modèle** et elle n'est pas lue comme une matrice : 16 lignes par
  jeton. Pas de Gram au sens habituel. Options à étudier : E8 au plus proche sans rétroaction à débit choisi, débit par ligne selon la
  fréquence des n-grammes, lignes jamais vues. **Mesure sa sensibilité** (KL en ne quantifiant qu'elle, à plusieurs débits) : elle pèse
  dans la taille sur disque et en RAM, pas dans la VRAM ni dans la vitesse.
- **MTP (2 Mds)** et **Vision** : recette V1 / V1.5 (E8 au plus proche, 4 et 5 bits visés) comme point de départ ; le MTP compte maintenant
  pour la **vitesse** (spéculation) : mesure son taux d'acceptation (§ 7.3).
- **Tête de sortie** (vocabulaire ~248 320 × 2048) : lue à chaque jeton ; son débit compte pour la vitesse autant que pour la KL.

### 4.4 Où la KL se perd
Sur une recette de départ (F1/V4 transposée, § 6.1), mesure la **contribution par groupe de tenseurs** : remets au professeur, à tour de
rôle, l'attention, DeltaNet, les experts, l'expert partagé, la tête, la PLE, et mesure la KL (méthode de `jobs/014_diag_agentic.py`). Fais-le
par domaine et, pour l'agentique, **par segment** (texte du modèle, raisonnement, appels d'outil, texte de l'utilisateur, déclarations
d'outils, réponses d'outil, système, jetons spéciaux), en adaptant les étiquettes au gabarit de Qwen4.

### 4.5 Ce que l'analyse doit trancher
Pour chaque piste de § 4.6 : vaut-elle une mesure, sur quel budget, combien de temps de pod ? Classe-les par gain attendu / coût.

### 4.6 Pistes d'amélioration à examiner (non testées ; c'est à toi de les trier)
Toutes restent dans la recette : E8, pas par ligne, LDLQ, codec FE8, sans apprentissage.
1. **Multiplicateurs par famille** (le levier qui a marché pour V1.5) : experts routés / expert partagé / DeltaNet / QSA / indexeur / tête /
   PLE / `embed`, à budget égal.
2. **Allocation par sensibilité mesurée** : le levier le plus fort de la littérature récente (NariQ, figure 1 : allocation par gradient de
   KL, deux tours). Nos deux essais précédents d'allocation ont échoué parce que leur **modèle** de sensibilité n'était pas prédictif ; ici,
   mesure la sensibilité **directement** (KL par famille et par bloc de couches à ±Δ bit), sur peu de configurations, et vérifie que la
   prédiction tient avant de l'appliquer.
3. **Calibration** : proportion agentique (conversations, outils, raisonnement) rendue avec le **gabarit de Qwen4**, et **traces générées
   par le modèle BF16 lui-même** (réponses et raisonnements écrits par le professeur), puisque c'est ce que le modèle produira en usage.
   Taille de la calibration au regard de la couverture des 256 experts.
4. **Objectif sur les jetons que le modèle écrit** : V1.5 perd surtout sur des jetons qu'il **lit** (réponses d'outil, système). Rapporte la KL
   sur les deux (jetons écrits par le modèle et jetons lus) et dis laquelle compte pour l'usage. Une pondération de la calibration vers les
   segments agentiques (sans apprentissage) est une variante légitime.
5. **Arrondi avec retour sur les sorties de couche** (« deux côtés », à la YAQA) : seulement si cela reste une variante de l'objectif LDLQ
   existant ; sinon, description dans le plan.
6. **Tête par bandes** de probabilité des jetons : débit plus haut pour les lignes des jetons fréquents.
7. **Rotations** : la recette n'en utilise pas ; elles exigeraient un support dans le runtime. Dans le plan seulement, chiffrées.
8. **Réglage des échelles et des normes par KL** (distillation, le plus petit gain de NariQ à 3 bits) : **interdit d'exécution** ; décris-le
   et chiffre-le dans le plan si tu penses qu'il vaut la peine.

---

## 5. Phase B — Plan d'adaptation (livrable `PLAN_ADAPTATION_LUMEN_V2.md`)

Écris le plan avant toute variante coûteuse. Il contient : la recette de départ (§ 6.1) ; les variantes retenues, chacune avec son
hypothèse, son coût en heures de pod, le budget d'octets auquel elle est mesurée et le critère de décision (enregistré **avant** la
mesure) ; l'ordre d'exécution ; le protocole d'évaluation (§ 6.2) ; ce qui est écarté et pourquoi ; le plan mémoire du pod (§ 3.1) ; le **budget d'heures et de dollars par étape** (§ 0 bis), qui tient dans le crédit.
**Envoie à l'opérateur un résumé du plan en dix lignes**, puis continue : il peut t'interrompre.

---

## 6. Phase C — Arrêter la recette Formic V2

### 6.1 Recette de départ (le témoin)
F1 + V4 transposée : E8-LDLQ, Gram par expert, multiplicateurs experts / reste comme V4 (à recaler sur le budget), petits tenseurs bit à
bit, calibration à la V1.5 rendue avec le gabarit de Qwen4. Mesurée **au budget de référence** de la phase C : un cœur en VRAM (tout sauf
PLE, Vision) d'environ **11 Go** (estimé ~2,5 bits par poids du cœur), PLE à un débit fixe choisi par toi (ex. 4 bits), annoncé.

### 6.2 Protocole d'évaluation
- Professeur : le modèle BF16. Logits sur tout le vocabulaire, KL(professeur ‖ élève) exacte, accord top-1.
- Domaines (au moins) : agentique (avec outils), raisonnement, code, mathématiques, conversation, multilingue (dont français), connaissances
  encyclopédiques, long contexte (≥ 8192 jetons), Vision (quelques invites). Avec et sans pensée.
- Agentique : par segment (§ 4.4). Sur des **traces générées par le BF16** (le modèle écrit ses réponses et ses appels d'outil) **et** sur
  des conversations existantes.
- Jeux : sélection (dev) et confirmation scellée, disjoints entre eux et de la calibration. Garde la confirmation pour la fin.
- Référence concurrente : si l'opérateur autorise un GGUF Unsloth (§ 3.4), sa KL **mesurée par toi** sur ton protocole, à octets égaux.

### 6.3 Variantes et sélection
Mesure les variantes du plan au budget de référence, sur la sélection, avec la **règle de décision du § 2 bis** (KL agentique d'abord,
sans dégrader la KL globale). Gèle les finalistes, puis lis la confirmation une fois. Écris la recette retenue, avec sa KL agentique par
segment comparée à celle du témoin.

---

## 7. Phase D — Courbe KL / taille et estimation de la vitesse

### 7.1 Courbe KL / taille (mesurée)
Avec la recette retenue, produis **au moins cinq** points de taille du cœur en VRAM, par exemple **~7, ~9, ~11, ~13, ~15 Go** (adapte pour
encadrer les seuils des machines du § 7.2), plus, à part, la courbe de la **table PLE** (KL selon son débit : par exemple 2, 3, 4, 6, 8 bits,
le cœur fixé). Chaque point = un vrai paquet relu depuis ses fichiers (puis supprimé si la place manque, manifeste conservé). Évalue chaque
point sur la sélection (et le point retenu sur la confirmation, une fois). Si le temps manque, mesure les points extrêmes et le centre avec
la passe complète, les autres avec une calibration réduite, **en le disant**.

### 7.2 Machines visées et ce qui doit tenir
Pour chaque machine : quelle taille de cœur tient **entièrement** en mémoire GPU avec le cache, l'état récurrent de DeltaNet, le contexte visé
(4 k, 32 k) et la marge du runtime ; où va la table PLE (VRAM, RAM, SSD) ; ce qui se passe si le cœur ne tient pas (experts en RAM lus par le
PCIe : la vitesse s'effondre, cf. V1.5 en hybride sur une RTX 2050 : ~6 jetons/s).

| Machine | Mémoire | Bande passante publiée (à vérifier) |
|---|---|---|
| RTX 3060 | 12 Go | 360 Go/s |
| RTX 4070 / 5070 | 12 Go | ~504 / ~672 Go/s |
| RTX 4060 Ti 16 Go / 5060 Ti 16 Go | 16 Go | 288 / 448 Go/s |
| RTX 3060 Ti | 8 Go | 448 Go/s |
| RTX 3090 | 24 Go | 936 Go/s |
| MacBook Air M3 | 24 Go unifiés (dont une partie seulement utilisable par le GPU) | ~100 Go/s |
| MacBook Air / Pro M4 16 Go | 16 Go unifiés | ~120 Go/s |

### 7.3 Modèle de vitesse (estimé, à étalonner)
- Octets lus par jeton généré = experts actifs (8 + partagé) + DeltaNet + QSA + tête + lignes PLE + état / cache, au débit de chaque famille.
- **Étalonne** l'efficacité réelle sur les chiffres connus du § 1.3 (V1 dense, V1.5 MoE) : rapport entre la vitesse mesurée et la borne
  « bande passante / octets par jeton ». Dis lequel des deux ressemble le plus à Qwen4 (experts de taille 512 : beaucoup de petites matrices,
  donc un risque de surcoût de lancement plus fort que V1.5).
- Ajoute le gain de la **spéculation MTP** à partir du taux d'acceptation **mesuré** en Python (le MTP quantifié propose, le professeur ou
  l'élève vérifie), sans le confondre avec la vitesse de base.
- Chaque chiffre de vitesse de la grille est **estimé**, avec un intervalle (pessimiste / central / optimiste) et ses hypothèses. Aucun
  runtime n'existe encore pour Qwen4.

---

## 8. Livrable final : la grille de décision (`GRILLE_TAILLE_KL_VITESSE.md`)

Une ligne par taille (petites, moyennes, grandes), par exemple :

| Taille du cœur en VRAM | Table PLE (débit, taille, où) | Paquet complet | **KL agentique (IC)** | KL réponses d'outil | KL globale (IC) | Appels valides | 12 Go | 16 Go | 3090 | MBA M3 24 Go | 3060 Ti 8 Go |
|---|---|---|---|---|---|---|---|---|---|---|---|
| … Go | … | … Go | **mesuré** | **mesuré** | **mesuré** | **mesuré** | tient / ne tient pas ; ~… j/s (**estimé**) | … | … | … | … |

Ajoute : la comparaison avec V1 et V1.5 (KL et vitesse) et, si autorisé, avec le GGUF Unsloth à taille comparable ; une **recommandation**
de 1 à 3 tailles cibles avec leurs raisons ; ce qui n'a **pas** été mesuré.
**Arrête-toi ici** : l'opérateur choisit la taille cible. La production du paquet final Formic V2 et le portage du runtime feront l'objet
d'un mandat suivant.

---

## 9. Quand t'arrêter et demander l'avis de l'opérateur

- Le modèle ne se charge pas sans code distant douteux, ou la révision change en cours de route.
- La mémoire du pod (GPU ou RAM) ne permet pas la passe même découpée ; ou le disque va manquer.
- Un téléchargement non autorisé par § 3.4 est nécessaire.
- Une piste demande un apprentissage, une rotation dans le runtime, ou un changement de critère déjà enregistré.
- Une étape dépasse nettement son estimation de temps dans le plan.
- Le crédit restant estimé approche **5 $** (§ 0 bis), ou une étape à venir ne tient pas dans le crédit restant.

## 10. Rapport attendu

En français, factuel, dans `RAPPORT_FORMIC_V2_PHASE1.md` et en réponse à l'opérateur : ce qui a tourné, avec quel résultat (chemins des
JSON) ; la recette retenue et ce qu'elle change par rapport à F1 / V1.5 ; la grille ; les tailles recommandées ; ce qui est écrit mais pas
exécuté ; les heures de pod consommées ; ce qui reste à faire. Chaque chiffre porte son étiquette : mesuré, publié, estimé, non testé.
