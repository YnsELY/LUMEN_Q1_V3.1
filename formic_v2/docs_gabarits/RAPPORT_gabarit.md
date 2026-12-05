# Formic V2 — Phase 1 : recette LUMEN pour Qwen4-35B-A3B et grille taille → KL → vitesse

**4–5 décembre 2026 — pod RunPod, 1 × RTX PRO 6000 Blackwell 96 Go.** Mandat : `PROMPT_AGENT_FORMIC_V2_QWEN4.md`. Analyse :
`ANALYSE_ARCHITECTURE_QWEN4.md`. Plan : `PLAN_ADAPTATION_LUMEN_V2.md`. Recette : `RECETTE_LUMEN_FORMIC_V2.md`. Grille de décision :
`GRILLE_TAILLE_KL_VITESSE.md`. Journal : `results/decisions_log.md`. Format repris de `formic_inkling/RAPPORT_INKLING_F1.md`.

> Vocabulaire : **mesuré** (cette campagne, fichiers bruts dans `results/`), **publié** (par un tiers, non reproduit), **estimé**
> (calcul de ma part), **non testé**. KL et accord top-1 ne sont pas des pourcentages de capacités. Les tailles sont en Go décimaux
> (10⁹ octets) ; la mémoire des machines est en Gio.

## Réponse en une page

**Ce qui a été fait (mesuré).**

1. **Installation (C0).** Le BF16 officiel (révision `849378c8…`) se charge avec l'architecture native de Transformers 5.26.0, sans code
   distant pour le modèle. Gabarit, pensée, appels d'outil, images et MTP vérifiés. Inventaire : 56,82 Mds de poids, dont 35,90 Mds
   dans le cœur en VRAM (texte 35,04 + MTP 0,86), 20,48 Mds dans la table PLE et 0,45 Md pour la Vision ; 3,32 Mds lus par jeton.
2. **Analyse et plan (A, B).** Deux documents écrits avant toute variante coûteuse.
3. **Recette (C).** Témoin T0 = F1 + V4 transposée, à 11,02 Go de cœur ; 14 variantes à octets réels égaux ; recette **R** = les trois
   changements que la règle enregistrée retient ; gel ; confirmation scellée lue une fois.
4. **Grille (D).** Huit tailles de cœur, de 6,3 à 23 Go. Chacune est un vrai paquet, produit par une passe complète (aucune
   calibration réduite), relu depuis ses fichiers sans une différence, évalué sur la sélection et la confirmation et sur 246 appels
   d'outil. À part : la table PLE de 2 à 8 bits en fichiers réels, l'acceptation du MTP quantifié à quatre tailles, un contrôle
   Vision, et un modèle de mémoire et de vitesse par machine.

**La recette R** est celle de F1 / V1.5 (réseau E8 à codes doublés, un pas FP16 par ligne, LDLQ par blocs de 8 colonnes, Gram par
expert, codec FE8, aucun apprentissage, architecture inchangée) avec trois changements mesurés :

* les **connexions hyper** des quatre flux résiduels (nouvelles dans Qwen4, laissées en BF16 par le témoin : 37 % des octets lus par
  jeton) sont quantifiées en E8-LDLQ à +4 bits, et leurs octets rendus aux experts ;
* **DeltaNet, QSA, tête et expert partagé reçoivent +2 bits** par rapport aux experts routés (au lieu de +1) : leur sensibilité par
  poids, mesurée, est 3,7 à 5,1 fois celle des experts ;
* la **calibration** reçoit 153 documents de sessions d'agent (trajectoires réelles et sessions écrites par le BF16 avec des outils
  simulés), en plus du mélange de V1.5 rendu avec le gabarit de Qwen4.

La table PLE (20,48 Mds de poids, hors VRAM) est quantifiée avec un seul pas pour toute la table, à 4 bits (10,24 Go).

**À octets égaux (cœur 11,03 Go), sur la confirmation scellée :**

| | KL agentique [IC 95 %] | KL des jetons écrits | KL globale [IC 95 %] | Top-1 |
|---|---:|---:|---:|---:|
| Témoin T0 (F1 + V4 transposée) | 1,154 [1,090 ; 1,214] | 0,0784 | 0,350 [0,331 ; 0,370] | 75,9 % |
| **Recette R** | **1,018** [0,955 ; 1,078] | **0,0565** | **0,304** [0,287 ; 0,323] | 77,7 % |
| R contre T0 | **−11,8 %** [−12,7 ; −10,9] | **−28,0 %** [−32,7 ; −23,7] | **−13,1 %** [−13,9 ; −12,3] | |

**Un plancher à connaître (mesuré).** Le professeur comparé à lui-même, avec une simple différence de taille de lot, donne déjà une KL
agentique de **0,55** sur l'ensemble des jetons (0,015 sur les jetons que le modèle écrit, 0,65 sur ceux qu'il lit) : sur les longues
réponses d'outil et les déclarations d'outils, le graphe de référence amplifie le moindre arrondi. Aucune quantification ne descend
sous ce fond. La KL des jetons écrits et la KL globale, elles, répondent normalement au débit.

**La grille (sélection P-Q dev ; détail, confirmation et vitesses dans `GRILLE_TAILLE_KL_VITESSE.md`) :**

{{T:resume}}

**Trois constats.**

* **À partir de 21 Go de cœur, le modèle quantifié est au niveau du bruit numérique du professeur** sur ce que le modèle écrit (KL
  {{n:R21:ec}} à 21 Go, {{n:R23:ec}} à 23 Go, pour 0,015 quand le BF16 est comparé à lui-même) ; la KL agentique tout jeton ({{n:R21:ag}}, puis
  {{n:R23:ag}}) approche le fond de 0,55.
* **Entre 10 et 15 Go, chaque Go compte ; sous 10 Go, le modèle se défait.** De 10 à 15 Go, la KL des jetons écrits est divisée par
  {{div:R10:R15:ec}} et la KL globale par {{div:R10:R15:gl}}. À 6,3 Go : KL globale {{n:R6p3b:gl}}, top-1 {{n:R6p3b:top1}} %, {{tc:R6p3b:valide}} % d'appels d'outil valides. Qwen4
  n'active que 3,3 Mds de poids par jeton : il supporte mal les bas débits.
* **La vitesse (estimée) dépend peu de la taille** tant que le cœur tient en VRAM : étalonné sur V1 et V1.5, le modèle dit que Qwen4
  est limité par le nombre de matrices appliquées par jeton (~1 280), pas par les octets lus. Sur chaque machine, le bon choix est donc
  le plus gros cœur qui tient. Sans spéculation MTP, Formic V2 serait un peu plus lent que V1.5 ; avec elle (82 à 86 % des jetons
  proposés acceptés, mesuré) il passe devant ; regrouper les experts dans le runtime donnerait un vrai écart.

**Tailles recommandées** (la décision revient à l'opérateur) :

1. **21 Go de cœur pour la RTX 3090 24 Go** : jetons écrits au niveau du bruit du professeur ({{n:R21:ec}}), KL globale {{n:R21:gl}} ; {{v:R21:m3090:marge32}} Go de marge avec
   32 k jetons de contexte ; ~{{v:R21:m3090:c}} jetons/s estimés, ~{{v:R21:m3090:mtp}} avec MTP. Le cœur de 23 Go tient aussi (marge {{v:R23:m3090:marge32}} Go) pour
   un gain de {{pct:R21:R23:gl}} sur la KL globale.
2. **15 Go pour le MacBook Air M3 24 Go et les cartes de 16 Go** : KL agentique {{n:R15:ag}}, jetons écrits {{n:R15:ec}}, KL globale
   {{n:R15:gl}} ; table PLE sur SSD sur le Mac ; ~{{v:R15:mM3:c}} → ~{{v:R15:mM3:mtp}} jetons/s estimés sur le M3. Repli à 14 Go ({{n:R14:ec}} / {{n:R14:gl}}) si la
   mémoire réelle du runtime dépasse l'estimation (marge de {{v:R15:m4060:marge32}} Go sur une carte de 16 Go, {{v:R15:mM3:marge32}} Go sur le M3, à 32 k jetons).
3. **11 Go pour les cartes de 12 Go** : KL agentique {{n:R11:ag}}, jetons écrits {{n:R11:ec}}, KL globale {{n:R11:gl}} ; tient jusqu'à
   ~{{v:R11:m3060:ctx}} k jetons de contexte ; ~{{v:R11:m3060:c}} → ~{{v:R11:m3060:mtp}} jetons/s estimés sur une RTX 3060. Repli à 10 Go ({{n:R10:ec}} / {{n:R10:gl}}) pour 32 k jetons.
4. **Cartes de 8 Go** : aucun paquet fidèle ne tient en entier. Piste non testée : le cœur de 10 Go en mode hybride, experts peu
   sollicités en RAM (~{{v:R10:m3060ti:hc}} jetons/s estimés sur une RTX 3060 Ti, fourchette {{v:R10:m3060ti:hp}} à {{v:R10:m3060ti:ho}}).

Les tailles exactes peuvent être ajustées au dixième de Go une fois la mémoire du runtime mesurée : un paquet se refait en ~25 min
de GPU avec ce code.

**Ce qui n'a pas été fait.** Aucun runtime, donc aucune vitesse mesurée. Aucune tâche d'agent de bout en bout. Aucun GGUF concurrent
mesuré (accord requis). Contexte limité à 12 288 jetons à l'évaluation. Aucun apprentissage (interdit ; pistes décrites dans le plan).

**Budget.** {{HEURES}} h de pod à la clôture de ce rapport, soit ~{{DOLLARS}} $ sur 40 $ ; ~{{RESTE}} $ restants.

---

{{SECTIONS_1_6}}

{{SECTIONS_7_8}}

## 9. Phase D : taille, table PLE, MTP, Vision, machines

### 9.1 Courbe KL / taille — mesuré

Recette R inchangée à chaque taille : mêmes rapports de multiplicateurs, `m` calé sur le budget de cœur, la tête absorbe le reliquat
(écart au budget ≤ {{ecart:max}} %). Même calibration `cal_B` complète pour tous les points. Une taille coûte ~24 min : passe (13 min),
sélection et confirmation (4 min), relecture du paquet (1 min), 246 appels d'outil (5 min). Chaque paquet a été relu depuis ses
fichiers FE8 : 20 894 matrices E8 et 477 petits tenseurs, **0 différence** avec les poids évalués, à toutes les tailles ; puis
supprimé (manifestes dans `results/manifests/manifest_R*.json`).

{{T:kl}}

La confirmation des tailles de la grille a été lue une fois, à la fin (`results/confirmation_R11_*.json`) : ces tailles appliquent la
recette gelée et ne sont pas des candidats à une sélection. KL globale de la confirmation rapportée à celle de la sélection, de la
plus petite taille à la plus grande : {{cpct:R6p3b:gl}}, {{cpct:R10:gl}}, {{cpct:R11:gl}}, {{cpct:R14:gl}}, {{cpct:R15:gl}}, {{cpct:R18:gl}}, {{cpct:R21:gl}}, {{cpct:R23:gl}} ; KL agentique : {{cpct:R6p3b:ag}}, {{cpct:R10:ag}},
{{cpct:R11:ag}}, {{cpct:R14:ag}}, {{cpct:R15:ag}}, {{cpct:R18:ag}}, {{cpct:R21:ag}}, {{cpct:R23:ag}}. Les deux moitiés donnent le même classement et la même pente.

Par domaine (KL, sélection) :

{{T:domaines}}

Agentique par segment (KL, sélection) :

{{T:segments}}

Appels d'outil (246 tâches à un tour, glouton) :

{{T:appels}}

Lecture :

* **Sous 10 Go, le modèle se défait.** À 6,3 Go (experts à ~1,2 bpw) : KL globale {{n:R6p3b:gl}}, top-1 {{n:R6p3b:top1}} %, {{tc:R6p3b:parse}} % d'appels
  d'outil qui se parsent encore ({{tc:R6p3b:valide}} % de valides). Le paquet n'est pas utilisable comme agent.
* **De 10 à 15 Go, la pente est forte.** KL des jetons écrits {{n:R10:ec}} → {{n:R15:ec}} (÷ {{div:R10:R15:ec}}) ; KL globale {{n:R10:gl}} → {{n:R15:gl}}
  (÷ {{div:R10:R15:gl}}). Un Go de plus vaut {{pct:R10:R11:gl}} de KL globale entre 10 et 11 Go, encore {{pct:R14:R15:gl}} entre 14 et 15 Go.
* **De 15 à 21 Go, le gain continue en ralentissant** : KL globale {{n:R15:gl}} → {{n:R18:gl}} → {{n:R21:gl}} ; les jetons écrits passent sous
  le bruit numérique du professeur (0,015) à 21 Go ({{n:R21:ec}}).
* **Au-delà** : à 23 Go, {{n:R23:ec}} sur les jetons écrits et {{n:R23:gl}} de KL globale, soit {{pct:R21:R23:gl}} pour 2 Go de plus.
* **La KL agentique tout jeton** descend de {{n:R10:ag}} (10 Go) à {{n:R23:ag}} (23 Go) et bute sur le fond du professeur (0,55). Elle est
  portée par les jetons lus : réponses d'outil {{n:R10:outil}} → {{n:R23:outil}}.
* **Le format des appels d'outil tient dès 10 Go** : {{tc:R10:valide}} à {{tc:R14:valide}} % d'appels « valides » selon la taille pour 56,9 % au BF16 (les écarts
  de 2 à 3 points sont dans le bruit de 246 tâches) ; la part des appels identiques à ceux du BF16 monte de {{tc:R10:comme_bf16}} % (10 Go) à
  {{tc:R23:comme_bf16}} % (23 Go).
* Tous les domaines suivent la même pente ; multilingue et conversation gagnent le plus entre 11 et 14 Go ({{n:R11:multi}} → {{n:R14:multi}} ;
  {{n:R11:conv}} → {{n:R14:conv}}).

### 9.2 Table PLE — mesuré

Cœur de 11,03 Go fixé ; chaque débit écrit en 128 fichiers FE8 réels ; trois fragments relus et comparés aux lignes évaluées.

{{PLE}}

* À partir de 4 bits, la table quantifiée vaut la table BF16 : les écarts entre 4, 6, 8 et 16 bits sont dans le bruit.
* 3 bits (7,68 Go) : +0,8 % de KL agentique, +1,0 % de KL globale, code +5 %. 2 bits (5,12 Go) : +4,4 %, +6,4 %, code +34 %.
* La règle « un pas pour toute la table » tient parce que toutes les lignes utiles ont la même norme (`results/ple_regle_criblage.json`).
* La table ne compte ni dans la VRAM ni dans la vitesse : 16 lignes de 128 poids lues par jeton.

### 9.3 MTP — mesuré (taux d'acceptation, pas une vitesse)

`generate(use_mtp=True)` de Transformers, 40 invites (16 appels d'outil, 12 conversations, 12 raisonnements), 96 jetons gloutons. Le MTP
propose un jeton par passe ; le modèle principal le vérifie. MTP quantifié = bloc fixe du paquet (E8 au plus proche, 429 Mo).

{{MTP}}

* Le MTP supporte la quantification : 86,9 % à 4 bpw contre 87,1 % en BF16 ; 83,7 % à 3 bpw.
* L'acceptation suit la fidélité de l'élève : {{a:R6p3b}} % à 6,3 Go, {{a:R11}} % à 11,03 Go, {{a:R15}} % à 15 Go, {{a:R18}} % à 18 Go, pour 86,9 %
  avec le professeur. Pour les autres tailles, le modèle de vitesse interpole.
* Bloc MTP mesuré : 0,859 Md de poids (publié : ~2 Mds).

### 9.4 Vision — mesuré, contrôle seulement

8 images synthétiques (formes, texte, histogramme, tableau, code, panneau), prétraitement écrit à la main. Tour Vision à 5 bpw
(279 Mo) avec le texte du professeur : KL 0,038, top-1 96,4 %. Élève de 11,03 Go : KL 0,281 avec la tour BF16, 0,289 avec la tour à
5 bpw ; top-1 89,2 %. La tour quantifiée ne coûte presque rien ; ce n'est pas une évaluation de la Vision.
(`results/vision_check.json`, `results/vision_R11.json`)

### 9.5 Mémoire par machine — estimé

Mémoire hors poids (`jobs/050_vitesse.py`) : 0,8 Go d'exécution (hypothèse) ; état récurrent des 30 couches DeltaNet : 63 Mo,
indépendant du contexte ; cache clé-valeur des 10 couches QSA et clés de l'indexeur : 21,1 Ko par jeton de contexte (0,09 Go à 4 k
jetons, 0,69 Go à 32 k) ; 0,5 Go pour l'affichage sur une carte de bureau (hypothèse) ; Mac : 2/3 de la mémoire unifiée utilisables
par le GPU (limite par défaut de Metal sur ces machines, publié, non vérifié).

{{T:seuils}}

**Correction faite en cours de campagne** (5 décembre, 04:20 UTC) : la première version du modèle comptait la mémoire des cartes en Go
décimaux ; elle est en Gio. Les seuils annoncés à l'opérateur avant cette heure (10,55 / 14,55 / 21,95 Go) étaient trop prudents de
0,6 à 1,8 Go. Les points à 15 et 23 Go ont été ajoutés à la grille pour cette raison.

Si le cœur ne tient pas en entier, les experts qui débordent en RAM sont lus par le PCIe. Le mandat cite V1.5 en hybride sur une
RTX 2050 (~6 jetons/s, chiffre de l'opérateur) : plus de la moitié du modèle y était hors d'une carte de portable. Pour un cœur qui
dépasse la VRAM de 20 à 40 %, une estimation (**non testée**) est moins sévère. Hypothèses : matrices lues en entier en VRAM, `embed`
en RAM, experts les plus sollicités en VRAM, les autres envoyés à la demande ; part des activations hors VRAM **mesurée** sur la
calibration (`results/pass_R*.json` : la moitié la plus sollicitée des experts reçoit ~75 % des activations) ; lien à 3 / 8 / 16 Go/s
et 60 / 30 / 15 µs par transfert (hypothèses non étalonnées).

{{T:hybride}}

### 9.6 Modèle de vitesse — estimé, à étalonner sur le runtime

Temps d'une passe = octets lus / (bande passante × rendement) + nombre de lancements × temps par lancement.

* **Octets lus par jeton** : 8 experts routés par couche (1,007 Md de poids), plus tout ce qui est lu en entier : DeltaNet (1,007 Md),
  tête (0,509), connexions hyper (0,340), QSA (0,273), expert partagé (0,126), petits tenseurs en BF16 (0,063), chacun à son débit réel.
* **Lancements** : une matrice appliquée = un lancement ; **1 276 par jeton** (716 si le runtime regroupe les 8 experts d'une couche).
* **Étalonnage** sur les deux points de l'opérateur par machine (V1 dense : 64 et 9,6 jetons/s ; V1.5 MoE : 68 et 17 jetons/s).
  {{ETALONNAGE}}. Hypothèses estimées d'après les rapports du dépôt (`formic_runtime/` n'est pas dans cette branche) : V1 lit 8,99 Go
  et applique ~500 matrices par jeton ; V1.5 lit 1,57 Go et en applique ~1 100.
* **Qwen4 ressemble à V1.5, en plus marqué** : sur la 3090, 80 à 90 % du temps d'une passe est fait de lancements.
* **Spéculation MTP** : une passe traite 2 jetons (matrices denses lues une fois, experts des deux jetons, couche MTP en plus) et produit
  1 + a jetons, a = acceptation mesurée (interpolée en taille entre les élèves mesurés). Gain estimé : environ +20 à +25 % à partir de
  10 Go de cœur.
* **Intervalle** : pessimiste = temps par lancement × 1,3, sans MTP ; central = étalonné, sans MTP ; optimiste = experts regroupés et MTP.

Jetons par seconde, central [pessimiste ; optimiste], puis central avec MTP :

{{T:machines}}

Repères de l'opérateur : RTX 3090 : V1 64, V1.5 68 jetons/s ; MacBook Air M3 : V1 9,6, V1.5 17 ; RTX 3060 Ti 8 Go : V1 27.
Au plus gros cœur qui tient, Formic V2 est estimé à ~{{v:R21:m3090:c}} jetons/s sur la 3090 sans MTP, ~{{v:R21:m3090:mtp}} avec, ~{{v:R21:m3090:opt}} si le runtime
regroupe aussi les experts ; à ~{{v:R15:mM3:c}}, ~{{v:R15:mM3:mtp}} et ~{{v:R15:mM3:opt}} sur le MacBook Air M3. Sans spéculation ni regroupement, il ne ferait donc pas mieux que
V1.5 ; avec le MTP il est au niveau ou légèrement devant ; le regroupement des experts est ce qui donnerait un vrai écart. Ces
écarts dépendent du runtime, pas de la quantification : la taille ne change la vitesse que de quelques pour cent.

## 10. Écarts au mandat et limites

* **Critère.** La règle enregistrée n'a pas été modifiée. Le plancher de 0,55 de la KL agentique tout jeton a été signalé à
  l'opérateur à 21:27 UTC ; sa réponse (00:34 UTC) laisse le choix à l'agent et rappelle le but : la KL la plus basse sur l'ensemble
  du modèle, et en particulier sur l'agentique. La KL des jetons écrits est rapportée partout à côté.
* **Modèle de mémoire corrigé à 04:20 UTC** (Go décimaux → Gio, § 9.5) : deux messages envoyés à l'opérateur avant cette heure donnaient
  des seuils trop prudents. Aucune mesure n'est touchée.
* **Modèle de vitesse corrigé à 04:52 UTC** : les octets lus par jeton reposaient sur le coût « idéal » affiché par la passe, faux
  au-delà de ~8 bpw (connexions hyper des cœurs de 18 Go et plus) ; remplacé par les débits réels des manifestes. Les journaux et
  `variant_R*.json` gardent ce coût idéal erroné (`ideal_bykind.hc`) : seuls les octets réels font foi, partout dans ce rapport.
* **Point de 6,3 Go refait.** La première passe à cette taille (R6p3) avait poussé la tête de sortie à 1,32 bpw pour fermer le budget :
  à ~1,2 bpw les experts coûtent ~2,5 % de plus que l'estimation étalonnée à 11 Go, et la tête absorbe le reliquat. Ce point sort de la
  grille (KL globale 1,23, 6 % d'appels valides : il mesurait surtout cette tête écrasée) ; il est remplacé par R6p3b, même budget, plan
  recalé sur la première passe. Aux autres tailles l'écart est de l'autre signe et petit : la tête finit jusqu'à 0,6 bit au-dessus de
  son débit nominal (`RECETTE_LUMEN_FORMIC_V2.md` § 4 bis).
* **La tête absorbe le reliquat du budget dans toutes les variantes** : son débit réel va de 3,01 bpw (V3c) à 3,58 bpw (V1), pour
  3,15 dans T0. Les comparaisons restent à octets réels égaux, mais l'attribution fine d'un gain à un seul levier en est un peu
  brouillée : une part du gain de V1 et V1b sur la KL globale (tête à 3,5 à 3,6 bpw) vient de la tête. La KL agentique tout jeton, qui
  décide dans la règle, n'y est presque pas sensible (tête remise au professeur dans T0 : −0,8 %).
* **Budget des variantes** : écart de 0,071 % en faveur des variantes contre T0 avant 23:50 UTC (réserve des petits tenseurs),
  corrigé ensuite ; voir `results/decisions_log.md`.
* **Plan factoriel** : les variantes ont été mesurées contre T0 (et contre la variante de même calibration pour V5, V7), puis la
  combinaison contre chaque variante retenue, au lieu de changer de référence à chaque étape.
* **Contexte long** : fenêtres plafonnées à 12 288 jetons (mémoire de l'attention de référence) ; le mandat demandait jusqu'à 32 k.
* **Confirmation des tailles de la grille** : lue pour toutes les tailles (une fois, à la fin), et pas seulement pour la taille
  retenue, puisque la taille n'est pas encore choisie.
* **Téléchargements** : noyaux compilés récupérés par le paquet `kernels` au premier chargement (~826 Mo, jamais chargés, désactivés
  ensuite) ; `tiktoken` et `pillow` installés ; deux jeux de trajectoires d'agents nouveaux, lus en flux (bien moins de 5 Go).
* **Concurrent** : aucun GGUF Unsloth téléchargé ni mesuré (accord de l'opérateur requis, chargeur à écrire).
* **Disjonction dev / conf** : par identifiant de source et par dépôt de code pour les trajectoires ; les sessions à outils simulés
  de dev et de conf tirent leurs fichiers et articles de réserves distinctes.
* **Vision** : 8 images synthétiques ; ce n'est pas une évaluation.
* **Une seule graine** partout ; les intervalles ne couvrent que le tirage des fenêtres. Diagnostics par famille sur une partie de la
  sélection. Le fond agentique (0,55) et le bruit des jetons écrits (0,015) sont mesurés sur un tiers des fenêtres agentiques, avec une
  perturbation de lot : ce sont des repères, pas des bornes exactes.
* **Appels d'outil** : contrôle de format sur des tâches à un tour ; le BF16 n'y obtient que 56,9 % d'arguments « attendus », ce qui
  mesure autant le jeu que le modèle. Aucune tâche d'agent de bout en bout.
* **Aucun runtime** : toutes les vitesses sont des estimations étalonnées sur deux points de deux autres modèles.
* **Poussé hors du pod** : la branche `formic-v2` sur GitHub, sur instruction de l'opérateur (code, documents, résultats, journaux ;
  ni poids ni données tierces).
* **Disque** : `/workspace` est sur le disque du conteneur ; les paquets n'existent plus, seuls leurs manifestes sont archivés.

## 11. Ce qui est écrit mais pas exécuté

* `jobs/090_V6_couv.py` : témoin avec une calibration brute doublée (`cal_w2`, 1 280 documents), prévue parce que 6,4 % des experts
  étaient sous le seuil de couverture. Repoussée (une calibration de 1 593 documents ne tient pas en mémoire dans la recette : son
  résultat n'aurait pas pu y entrer), puis retirée de la file après le gel.
* `jobs/038_R8p5.py` (cœur de 8,5 Go) : remplacé par les points à 15 et 23 Go.
* Pistes avec apprentissage (codes, pas, distillation des experts, adaptateurs) : **interdites par le mandat**, seulement décrites et
  chiffrées dans `PLAN_ADAPTATION_LUMEN_V2.md` § 6 et `ANALYSE_ARCHITECTURE_QWEN4.md` § 6.
* Rangement de la table PLE pour un accès direct sur SSD : décrit dans la grille, non écrit.

## 12. Heures de pod et budget

Tarif 2,72 $/h, crédit 40 $. Journal complet : `results/budget_pod.json`. L'entrée de 01:57 compte 13 variantes : ce sont 13 jobs pour
14 variantes (V5a et V5b partagent un job).

{{BUDGET}}

Ordres de grandeur mesurés : chargement du professeur 15 s ; passe complète 8,6 min (témoin) à 13,5 min (recette, connexions hyper
quantifiées et calibration de 793 documents) ; une variante évaluée 14 à 19 min ; une taille de la grille ~24 min.

## 13. Ce qui reste à faire

1. **Choisir la ou les tailles cibles** (opérateur), puis produire les paquets finaux : ~25 min de GPU par taille avec ce code, plus
   l'assemblage (table PLE, Vision, manifeste, somme de contrôle). Les paquets de la grille n'ont pas été conservés.
2. **Runtime** (mandat suivant) : Gated DeltaNet, QSA et son indexeur, connexions hyper, lecture de la table PLE en RAM ou sur SSD,
   spéculation MTP, regroupement des 8 experts d'une couche. Mesurer alors les vitesses : le modèle de ce rapport donne les deux
   constantes à étalonner (rendement, temps par lancement) et dit où est le temps. Tester aussi le mode hybride (§ 9.5), qui décide
   du sort des cartes de 8 Gio et permettrait un cœur plus gros sur les cartes de 12 et 16 Gio.
3. **Valider la mémoire réelle** sur une carte de 12 Gio et sur le MacBook Air M3 avant de figer les tailles de 11 et 15 Go : les
   marges estimées sont de quelques centaines de Mo.
4. **Concurrent** : mesurer un GGUF Unsloth sur P-Q, si l'opérateur l'autorise (téléchargement de 23 à 36 Go et chargeur à écrire).
5. **Agentique de bout en bout** : exécuter de vraies tâches d'agent avec le paquet choisi ; la KL ne les remplace pas.
6. **Contexte au-delà de 12 288 jetons** : demande un graphe d'évaluation moins gourmand que l'attention de référence.

## Annexe — ce qui a tourné et où sont les preuves

Les journaux des jobs sont dans `pod_artifacts/logs/` sous le nom qu'ils portaient dans la file (parfois différent du nom du script).

| Étape | Script | Résultat | Fichiers |
|---|---|---|---|
| Vérification du pod, produit BF16 | `jobs/001_c0_verif.py` | conforme | `results/env.json`, `results/c0_verif.json` |
| Inventaire des tenseurs | `jobs/000_inventaire_entetes.py`, `jobs/011_inventaire.py` | 56,82 Mds de poids | `results/checkpoint_headers_qwen4.json`, `results/inventaire_qwen4.json` |
| Données, protocole P-Q | `data/*.py` | 150 + 154 fenêtres, 5 calibrations | `results/protocol_pq.json` |
| Sessions écrites par le BF16 | `jobs/002_teacher_gen.py`, `jobs/009_teacher_gen_cal.py` | 104 sessions d'évaluation, 66 de calibration | journaux |
| Cache du professeur | `jobs/003_teacher_cache.py` | états finaux aux positions notées | `results/teacher_cache.json` |
| Blocs fixes (MTP, Vision) | `jobs/005_fixed_blocks.py` | 429 Mo et 279 Mo, relus | `results/fixed_blocks.json` |
| Règle de la table PLE | `jobs/006_ple_regle.py` | un pas global, 4 bits | `results/ple_regle_criblage.json`, `results/ple_choice.json` |
| Plancher numérique | `jobs/010_diag_sensibilite_lue.py` | 0,553 / 0,015 | `results/diag_sensibilite_lue.json` |
| Témoin T0 | `jobs/007_T0.py` | § 5 | `results/variant_T0.json`, `results/pq_dev_T0.json`, `results/toolcalls_T0.json`, `results/budget_reference.json` |
| Diagnostic par famille | `jobs/008_diag.py` | § 6 | `results/diag_T0.json` |
| 14 variantes | `jobs/012` à `jobs/021d` | § 7 | `results/variant_V*.json`, `results/pq_dev_V*.json`, `results/compare_*_dev.json` |
| MTP avec le professeur | `jobs/023_mtp_professeur.py` | 87,1 % ; 86,9 % à 4 bpw | `results/mtp_acceptance_professeur.json` |
| MTP avec les élèves de la grille | `jobs/039_mtp_eleve_template.py` (`036b`, `037b`, `038c`, `038f`) | § 9.3 | `results/mtp_acceptance.json` |
| Vision | `jobs/040_vision.py` | § 9.4 | `results/vision_check.json`, `results/vision_R11.json` |
| Recette R, table PLE, MTP | `jobs/032_R11.py` | § 8, § 9.2, § 9.3 | `results/recette_R.json`, `results/variant_R11.json`, `results/ple_courbe.json`, `results/mtp_acceptance.json` |
| Gel et confirmation | `jobs/062_gel.py` | § 8 | `results/selection.lock.json`, `results/confirmation_T0_R11.json`, `pod_artifacts/sealed/` |
| Grille (7 autres tailles ; 6,3 Go refait) | `jobs/033` à `jobs/038e` | § 9.1 | `results/variant_R*.json`, `results/pq_dev_R*.json`, `results/toolcalls_R*.json`, `results/confirmation_R11_*.json` |
| Mémoire et vitesse | `jobs/050_vitesse.py` | § 9.5, § 9.6 | `results/vitesse.json` |
| Tableaux et documents | `jobs/060_tables.py`, `jobs/061_grille.py`, `jobs/063_assemble_docs.py` | ce rapport, la grille | `results/grille_tables.json`, `docs_gabarits/` |
