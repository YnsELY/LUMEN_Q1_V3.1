# Formic V2 — Grille de décision : taille → KL → vitesse par machine

**5 décembre 2026 — pod RunPod, 1 × RTX PRO 6000 Blackwell 96 Go.** Livrable 4 du mandat `PROMPT_AGENT_FORMIC_V2_QWEN4.md` (§ 7 et § 8).
Recette : `RECETTE_LUMEN_FORMIC_V2.md`. Rapport : `RAPPORT_FORMIC_V2_PHASE1.md`. Preuves : `results/` (`variant_R*.json`,
`pq_dev_R*.json`, `confirmation_*.json`, `toolcalls_R*.json`, `ple_courbe.json`, `mtp_acceptance*.json`, `vitesse.json`).
**La décision de la taille cible revient à l'opérateur.**

> Vocabulaire : **mesuré** (cette campagne), **publié** (par un tiers, non reproduit), **estimé** (calcul de ma part), **non testé**.
> Les KL sont **mesurées**. Tout ce qui concerne la mémoire des machines et la vitesse est **estimé** : aucun runtime n'existe pour
> Qwen4. KL et accord top-1 ne sont pas des pourcentages de capacités. Les tailles de paquet sont en Go décimaux (10⁹ octets) ; la
> mémoire des machines est en Gio (une carte « 12 Go » a 12,88 Go).

## 1. Réponse courte

La recette est la même à toutes les tailles ; seule la taille du cœur en VRAM change. Chaque ligne de la grille est un vrai paquet,
produit par une passe complète, relu depuis ses fichiers (0 différence avec les poids évalués), puis supprimé (manifeste conservé).

**Vos trois machines :**

| Votre machine | Option conseillée | KL agentique | KL des jetons écrits | KL globale | Le cœur tient-il en entier ? (estimé) | Vitesse estimée, sans MTP → avec MTP |
|---|---|---:|---:|---:|---|---|
| **RTX 3090 24 Go** | cœur **21 Go** ; table PLE à 4 bits en RAM ; paquet {{p:R21}} Go | {{n:R21:ag}} | {{n:R21:ec}} | {{n:R21:gl}} | oui, {{v:R21:m3090:marge32}} Go de marge avec 32 k jetons de contexte | ~{{v:R21:m3090:c}} → ~{{v:R21:m3090:mtp}} jetons/s |
| | variante : cœur 23 Go ; paquet {{p:R23}} Go | {{n:R23:ag}} | {{n:R23:ec}} | {{n:R23:gl}} | oui, {{v:R23:m3090:marge32}} Go de marge à 32 k | ~{{v:R23:m3090:c}} → ~{{v:R23:m3090:mtp}} |
| **Carte de 12 Go** (RTX 3060, 4070, 5070) | cœur **11 Go** ; table PLE à 4 bits (ou 3) en RAM ; paquet {{p:R11}} Go ({{p3:R11}}) | {{n:R11:ag}} | {{n:R11:ec}} | {{n:R11:gl}} | oui jusqu'à ~{{v:R11:m3060:ctx}} k jetons de contexte ({{v:R11:m3060:marge4}} Go de marge à 4 k) | ~{{v:R11:m3060:c}} → ~{{v:R11:m3060:mtp}} (RTX 3060) ; ~{{v:R11:m5070:c}} → ~{{v:R11:m5070:mtp}} (RTX 5070) |
| | repli : cœur 10 Go ; paquet {{p:R10}} Go | {{n:R10:ag}} | {{n:R10:ec}} | {{n:R10:gl}} | oui, {{v:R10:m3060:marge32}} Go de marge à 32 k | ~{{v:R10:m3060:c}} → ~{{v:R10:m3060:mtp}} (RTX 3060) |
| **MacBook Air M3 24 Go** | cœur **15 Go** ; table PLE sur SSD ; paquet {{p:R15}} Go | {{n:R15:ag}} | {{n:R15:ec}} | {{n:R15:gl}} | oui, {{v:R15:mM3:marge32}} Go de marge à 32 k | ~{{v:R15:mM3:c}} → ~{{v:R15:mM3:mtp}} jetons/s |
| | repli : cœur 14 Go ; paquet {{p:R14}} Go | {{n:R14:ag}} | {{n:R14:ec}} | {{n:R14:gl}} | oui, {{v:R14:mM3:marge32}} Go de marge à 32 k | ~{{v:R14:mM3:c}} → ~{{v:R14:mM3:mtp}} |
| Carte de 8 Go (RTX 3060 Ti) | aucun cœur fidèle ne tient en entier ; piste **non testée** : cœur de 10 Go en mode hybride (§ 5) | {{n:R10:ag}} | {{n:R10:ec}} | {{n:R10:gl}} | non : {{v:R10:m3060ti:hf}} % des experts en VRAM, les autres en RAM | ~{{v:R10:m3060ti:hc}} [{{v:R10:m3060ti:hp}} ; {{v:R10:m3060ti:ho}}] sans MTP |
| *Repère : le BF16 contre lui-même (bruit numérique)* | — | *~0,55* | *0,015* | *~0,08 à 0,11* | — | — |

J'ai compris « 3060 Ti 12 Go » comme la classe des cartes de 12 Go (la RTX 3060 Ti existe en 8 Go, la RTX 3060 en 12 Go) ; les deux
cas sont dans le tableau. KL : sélection P-Q dev.

**Trois faits pour décider :**

1. **À 21 Go, le modèle quantifié est au niveau du bruit numérique du professeur** sur ce que le modèle écrit (KL {{n:R21:ec}} ; le BF16
   comparé à lui-même avec une autre taille de lot donne 0,015). Passer à 23 Go ne change plus la KL globale que de {{pct:R21:R23:gl}}. La 3090 peut recevoir un Formic V2 pratiquement
   indiscernable du BF16 dans ce graphe.
2. **Entre 10 et 15 Go, chaque Go compte ; sous 10 Go, le modèle se défait.** De 10 à 15 Go, la KL des jetons écrits est divisée par
   {{div:R10:R15:ec}} et la KL globale par {{div:R10:R15:gl}}. À 6,3 Go, la KL globale est de {{n:R6p3b:gl}}, le top-1 de {{n:R6p3b:top1}} % et {{tc:R6p3b:valide}} % seulement des appels d'outil
   sont valides : il n'y a pas de paquet fidèle qui tienne en entier sur une carte de 8 Go.
3. **La vitesse dépend peu de la taille** tant que le cœur tient en VRAM (**estimé**). D'après l'étalonnage sur Formic V1 et V1.5, Qwen4
   est limité par le nombre de matrices appliquées par jeton (~1 280), pas par les octets lus : sur la 3090, ~{{v:R10:m3090:c}} jetons/s à 10 Go
   et ~{{v:R21:m3090:c}} à 21 Go. Sur chaque machine, le bon choix est donc **le plus gros cœur qui tient**. Sans spéculation MTP, Formic V2
   serait un peu plus lent que V1.5 ; avec le MTP ({{a:R11}} à {{a:R18}} % des jetons proposés acceptés entre 11 et 18 Go, **mesuré**), il passe devant.

**Recommandation** (détail au § 7) :

Produire **trois paquets** avec la même recette : **11 Go** (cartes de 12 Go), **15 Go** (MacBook Air M3 24 Go et cartes de 16 Go)
et **21 Go** (RTX 3090). Ne pas produire de paquet de 6 à 7 Go pour les cartes de 8 Go. Les tailles exactes peuvent être ajustées au
dixième de Go quand la mémoire réelle du runtime sera connue : un paquet se refait en ~25 min de GPU avec ce code.

## 2. La grille (format du mandat § 8)

KL mesurées sur la sélection P-Q dev (150 fenêtres, dont 66 agentiques ; IC à 95 % par bootstrap des fenêtres). Colonnes des machines :
**estimé** ; « tient » = le cœur entier, le cache et l'état tiennent en mémoire GPU avec 32 k jetons de contexte ; vitesse centrale sans
spéculation MTP → avec spéculation MTP.

{{T:compacte}}

* **Cœur en VRAM** = fichiers FE8 réels des matrices E8 du texte + petits tenseurs en BF16 + bloc MTP (429 Mo). Table PLE et Vision à part.
* **Paquet complet** = cœur + table PLE à 4 bits (10,24 Go réels) + Vision à 5 bpw (0,28 Go). Avec la table à 3 bits : −2,56 Go.
* **Appels valides** : 246 tâches d'appel d'outil à un tour, en glouton ; part des tâches où l'appel se parse, vise les fonctions
  attendues et porte les arguments attendus. Le BF16 lui-même obtient 56,9 % : les arguments de référence du jeu ne sont pas toujours
  ceux que Qwen4 choisit. Les écarts de 2 à 3 points entre tailles sont dans le bruit de ce contrôle (246 tâches).
* **Repère du bruit numérique** (professeur contre lui-même avec une autre taille de lot, § 4 du rapport) : KL agentique ~0,55, qui est un
  fond qu'aucune quantification ne franchit ; jetons écrits 0,015 ; KL globale ~0,08 à 0,11 (estimé).

## 3. Détail des KL — mesuré

Sélection (dev) et confirmation (conf, 154 fenêtres dont 70 agentiques, scellée pendant toute la mise au point de la recette ; lue une
fois pour T0 et la taille de référence au gel, une fois pour les autres tailles à la fin de la grille).

{{T:kl}}

Par domaine (KL, sélection) :

{{T:domaines}}

Agentique par segment (KL, sélection). « Écrits » = ce que le modèle génère (texte, raisonnement, appels d'outil) ; « lus » = le reste.

{{T:segments}}

Appels d'outil :

{{T:appels}}

Lecture :

* **Sous 10 Go, le modèle se défait.** À 6,3 Go (experts à ~1,2 bpw) : KL globale {{n:R6p3b:gl}}, top-1 {{n:R6p3b:top1}} %, {{tc:R6p3b:parse}} % d'appels
  d'outil qui se parsent encore.
* **De 10 à 15 Go, la pente est forte.** KL des jetons écrits {{n:R10:ec}} → {{n:R15:ec}} (÷ {{div:R10:R15:ec}}) ; KL globale {{n:R10:gl}} → {{n:R15:gl}}
  (÷ {{div:R10:R15:gl}}). Un Go de plus vaut {{pct:R10:R11:gl}} de KL globale entre 10 et 11 Go, encore {{pct:R14:R15:gl}} entre 14 et 15 Go.
* **De 15 à 21 Go, le gain continue en ralentissant** : KL globale {{n:R15:gl}} → {{n:R18:gl}} → {{n:R21:gl}} ; les jetons écrits passent sous
  le bruit numérique du professeur (0,015) à 21 Go ({{n:R21:ec}}).
* **Au-delà** : à 23 Go, {{n:R23:ec}} sur les jetons écrits et {{n:R23:gl}} de KL globale, soit {{pct:R21:R23:gl}} pour 2 Go de plus.
* **La KL agentique tout jeton** descend de {{n:R10:ag}} (10 Go) à {{n:R23:ag}} (23 Go) et bute sur le fond du professeur (~0,55). Elle est
  portée par les jetons lus (réponses d'outil {{n:R10:outil}} → {{n:R23:outil}}), que le modèle ne génère jamais.
* **Le format des appels d'outil tient dès 10 Go** ; la part des appels identiques à ceux du BF16 monte de {{tc:R10:comme_bf16}} % (10 Go) à
  {{tc:R23:comme_bf16}} % (23 Go).
* **La confirmation reproduit la sélection** : même classement, même pente (KL globale de la confirmation rapportée à celle de la
  sélection : de {{cpct:R10:gl}} à 10 Go à {{cpct:R21:gl}} à 21 Go).

## 4. La table PLE (20,48 Mds de poids, hors VRAM) — mesuré

Cœur de 11,03 Go fixé, sélection P-Q dev. Chaque débit a été écrit en fichiers FE8 réels (128 fragments) ; trois fragments relus.

{{PLE}}

* **À partir de 4 bits, la table quantifiée vaut la table BF16** (écarts dans le bruit). Débit par défaut : 4 bits, 10,24 Go.
* **3 bits (7,68 Go)** : +0,8 % de KL agentique, +1,0 % de KL globale, +5 % sur le code. Bon choix quand la RAM est comptée.
* **2 bits (5,12 Go)** : +4,4 % et +6,4 % ; le code en souffre le plus (+34 %).
* Un seul pas pour toute la table (toutes les lignes utiles ont la même norme) ; quantification sans rétroaction.
* La table ne pèse ni dans la VRAM ni dans la vitesse : 16 lignes de 128 poids par jeton, soit 1 Ko à 4 bits.
* **Où la mettre.** Sur un PC : en RAM (il faut 10,24 Go libres à 4 bits, 7,68 Go à 3 bits) ou sur SSD. Sur un Mac, la mémoire est
  partagée avec le cœur : sur SSD. La lecture sur SSD est légère (16 petites lectures par jeton généré, **estimé**), mais le format FE8
  est un codage entropique par fragment, sans accès direct : le runtime devra ranger la table par blocs indexés (par exemple 64 lignes
  par bloc de ~4 Ko, avec une table d'adresses de ~13 Mo). **Non réalisé ici.**

## 5. Ce qui tient sur chaque machine — estimé

Mémoire hors poids retenue (`jobs/050_vitesse.py`) : 0,8 Go d'exécution (contexte CUDA ou Metal, tampons, logits ; hypothèse) ; état
récurrent des couches DeltaNet : 63 Mo, **indépendant de la longueur du contexte** ; cache clé-valeur des 10 couches QSA et clés de
l'indexeur : 21,1 Ko par jeton de contexte (0,09 Go à 4 k jetons, 0,69 Go à 32 k) ; 0,5 Go réservés à l'affichage sur une carte de
bureau (hypothèse) ; sur un Mac, 2/3 de la mémoire unifiée utilisables par le GPU (limite par défaut de Metal, publié, à vérifier ;
réglable).

{{T:seuils}}

* **Ces seuils ont une incertitude de quelques centaines de Mo** (mémoire d'exécution du futur runtime, autres applications ouvertes).
  Une taille dont la marge est inférieure à ~0,5 Go est à valider sur la machine avant d'être figée.
* **Correction du 5 décembre, 04:20 UTC** : la première version de ce tableau comptait la mémoire des cartes en Go décimaux. Les seuils
  annoncés avant cette heure (10,55 / 14,55 / 21,95 Go) étaient trop prudents de 0,6 à 1,8 Go.
* **Si le cœur ne tient pas en entier**, les experts qui débordent en RAM sont lus par le PCIe. Le mandat cite un cas où la vitesse
  s'effondre (V1.5 en hybride sur une RTX 2050 : ~6 jetons/s, chiffre de l'opérateur) : plus de la moitié du modèle y était hors
  d'une carte de portable. Pour un cœur qui dépasse la VRAM de 20 à 40 %, l'estimation ci-dessous est moins sévère.

**Mode hybride — estimé, non testé.** Hypothèses : les matrices lues en entier à chaque jeton restent en VRAM ; `embed` passe en RAM ;
les experts les plus sollicités remplissent la VRAM restante ; les autres restent en RAM et sont envoyés à la carte quand le routeur
les appelle. La part des activations qui tombent hors VRAM est **mesurée** sur la calibration (comptes de routage de chaque passe :
le routage est assez étalé, la moitié la plus sollicitée des experts reçoit ~75 % des activations). Le débit du lien et le surcoût
par transfert sont des **hypothèses non étalonnées** : 3 / 8 / 16 Go/s et 60 / 30 / 15 µs (pessimiste / central / optimiste).

{{T:hybride}}

Lecture : un cœur un cran au-dessus de ce qui tient perdrait de l'ordre de 10 à 25 % de vitesse pour un gain de fidélité net. **C'est
la seule voie pour les cartes de 8 Gio** (aucun cœur fidèle n'y tient en entier, voir la ligne 6,30 Go de la grille). Rien de cela
n'est mesuré : à valider dans le runtime avant d'y compter.

* `embed` (0,15 à 0,4 Go selon la taille) n'est lu qu'une ligne par jeton : le runtime peut le laisser en RAM pour gagner autant de VRAM.
* Le bloc MTP (0,43 Go) est compté dans le cœur.

## 6. Vitesse — estimé, à étalonner sur le runtime

**Formule.** Temps d'une passe du modèle principal = octets lus / (bande passante × rendement) + lancements × temps par lancement.

* **Octets lus par jeton** : les 8 experts routés de chaque couche (1,007 Md de poids), plus tout ce qui est lu en entier à chaque
  jeton : DeltaNet (1,007 Md), tête (0,509), connexions hyper (0,340), QSA (0,273), expert partagé (0,126), petits tenseurs en BF16
  (0,063), chacun à son débit réel.
* **Lancements par jeton** : une matrice appliquée = un lancement ; **1 276 par jeton** (716 si le runtime regroupe les 8 experts
  d'une couche en un lancement par matrice).
* **Étalonnage** sur les deux points fournis par l'opérateur pour chaque machine (Formic V1 dense : 64 et 9,6 jetons/s ; Formic V1.5
  MoE : 68 et 17 jetons/s) : deux équations, deux inconnues. {{ETALONNAGE}}. Hypothèses (**estimées** d'après les rapports du dépôt,
  `formic_runtime/` n'étant pas dans cette branche) : V1 lit 8,99 Go et applique ~500 matrices par jeton ; V1.5 lit 1,57 Go et en
  applique ~1 100. Les cartes NVIDIA sans mesure reprennent les constantes de la 3090 avec leur bande passante publiée.
* **Qwen4 ressemble à V1.5, en plus marqué** : beaucoup de petites matrices. Sur la 3090, 80 à 90 % du temps d'une passe est fait de
  lancements. C'est pourquoi la vitesse dépend si peu de la taille, et pourquoi le regroupement des experts dans le runtime compte
  plus que le débit.
* **Spéculation MTP** (acceptation **mesurée** en Python avec `generate(use_mtp=True)` de Transformers, 40 invites, 96 jetons gloutons) :

{{MTP}}

  Une passe avec MTP traite 2 jetons (matrices denses lues une fois, experts des deux jetons, couche MTP en plus) et produit 1 + a
  jetons, a = taux d'acceptation de l'élève (interpolé en taille entre les élèves mesurés). Gain estimé : environ +20 à +25 % à partir
  de 10 Go de cœur. Le MTP supporte la quantification : 86,9 % à 4 bpw contre 87,1 % en BF16.
* **Intervalle** : pessimiste = temps par lancement × 1,3, sans MTP ; central = constantes étalonnées, sans MTP ; « MTP » = central
  avec spéculation ; optimiste = experts regroupés et spéculation.

Jetons par seconde : central [pessimiste ; optimiste], puis central avec MTP.

{{T:machines}}

**Comparaison avec les versions précédentes** (jetons/s ; V1 et V1.5 : chiffres de l'opérateur ; V2 : estimé) :

| Machine | Formic V1 (dense 27B, 9,97 Go) | Formic V1.5 (MoE, 8,86 Go) | Formic V2 : cœur | sans MTP [pessimiste] | avec MTP | optimiste (experts regroupés et MTP) |
|---|---:|---:|---|---:|---:|---:|
| RTX 3090 24 Go | 64 | 68 | 21 Go | ~{{v:R21:m3090:c}} [{{v:R21:m3090:pess}}] | ~{{v:R21:m3090:mtp}} | ~{{v:R21:m3090:opt}} |
| | | | 11 Go | ~{{v:R11:m3090:c}} [{{v:R11:m3090:pess}}] | ~{{v:R11:m3090:mtp}} | ~{{v:R11:m3090:opt}} |
| MacBook Air M3 24 Go | 9,6 | 17 | 15 Go | ~{{v:R15:mM3:c}} [{{v:R15:mM3:pess}}] | ~{{v:R15:mM3:mtp}} | ~{{v:R15:mM3:opt}} |
| RTX 3060 Ti 8 Go | 27 | — | 10 Go en mode hybride (non testé) | ~{{v:R10:m3060ti:hc}} [{{v:R10:m3060ti:hp}}] | — | — |
| RTX 3060 12 Go | — | — | 11 Go | ~{{v:R11:m3060:c}} [{{v:R11:m3060:pess}}] | ~{{v:R11:m3060:mtp}} | ~{{v:R11:m3060:opt}} |

Sans spéculation ni regroupement des experts, **Formic V2 ne ferait pas mieux que V1.5** sur la 3090 et sur le M3 ; avec le MTP il est
au niveau ou légèrement devant ; le regroupement des experts est ce qui donnerait un vrai écart. Ces colonnes dépendent du runtime,
pas de la quantification.

Les KL publiées de V1 (0,1015 sur les 600 documents du protocole Formic, `formic_v7/RAPPORT_V7.md`) et de V1.5 (0,0584 sur P-I2, dont
0,232 en agentique, `formic_inkling/RAPPORT_INKLING_F1.md`) portent sur d'autres modèles et d'autres protocoles : elles ne se comparent
pas aux KL de cette grille. À débit comparable (~2,4 bpw), Qwen4 perd nettement plus (KL hors agentique ~0,20 à 11 Go) : tout indique un
modèle plus sensible à la quantification, sans que la comparaison soit rigoureuse.

**Repère publié** (Unsloth, GGUF, tailles **avec** la table PLE, non reproduit, protocole de KL inconnu) : UD-IQ2_XXS 23,4 Go,
UD-Q2_K_XL 27,7 Go, UD-IQ3_XXS 28,7 Go, UD-IQ4_XS 32,0 Go, UD-Q4_K_XL 36,2 Go. Aucun GGUF n'a été téléchargé ni mesuré : il faut
l'accord de l'opérateur et un chargeur à écrire.

## 7. Recommandation

**1. Cœur de 21 Go — RTX 3090 24 Go.** KL des jetons écrits au niveau du bruit du professeur ({{n:R21:ec}}), KL globale {{n:R21:gl}}, top-1 {{n:R21:top1}} %, {{tc:R21:comme_bf16}} %
d'appels d'outil identiques à ceux du BF16. {{v:R21:m3090:marge32}} Go de marge avec 32 k jetons de contexte. Vitesse estimée ~{{v:R21:m3090:c}} jetons/s, ~{{v:R21:m3090:mtp}} avec
MTP : à peine moins qu'un petit cœur (~{{v:R11:m3090:c}} à 11 Go). Le cœur de 23 Go tient aussi, avec {{v:R23:m3090:marge32}} Go de marge seulement à 32 k jetons,
pour {{pct:R21:R23:ag}} de KL agentique et {{pct:R21:R23:gl}} de KL globale. Si la KL passe avant tout et que la mémoire réelle du runtime le confirme,
c'est l'option la plus fidèle ; sinon 21 Go garde de la marge pour un gain que les jetons écrits ne voient déjà plus.

**2. Cœur de 15 Go — MacBook Air M3 24 Go et cartes de 16 Go.** KL agentique {{n:R15:ag}}, jetons écrits {{n:R15:ec}}, KL globale {{n:R15:gl}},
top-1 {{n:R15:top1}} %. Sur le Mac, la table PLE va sur SSD (le cœur et la table ne tiennent pas ensemble dans 24 Gio) ; marge de {{v:R15:mM3:marge32}} Go à
32 k jetons, si macOS laisse bien 16 Gio au GPU. Sur une carte de 16 Go : {{v:R15:m4060:marge4}} Go de marge à 4 k jetons, {{v:R15:m4060:marge32}} Go à 32 k. C'est
juste : si le runtime consomme plus que prévu, prendre 14 Go ({{n:R14:ag}} / {{n:R14:ec}} / {{n:R14:gl}} ; {{v:R14:m4060:marge32}} Go de marge à 32 k). Vitesse estimée :
~{{v:R15:mM3:c}} → ~{{v:R15:mM3:mtp}} jetons/s sur le M3, ~{{v:R15:m4060:c}} → ~{{v:R15:m4060:mtp}} sur une RTX 4060 Ti 16 Go, ~{{v:R15:m5060:c}} → ~{{v:R15:m5060:mtp}} sur une RTX 5060 Ti 16 Go.

**3. Cœur de 11 Go — cartes de 12 Go.** C'est la taille sur laquelle la recette a été mise au point, gelée et confirmée : KL agentique
{{n:R11:ag}}, jetons écrits {{n:R11:ec}}, KL globale {{n:R11:gl}}, top-1 {{n:R11:top1}} %, appels d'outil valides au niveau du BF16. Elle tient jusqu'à ~{{v:R11:m3060:ctx}} k
jetons de contexte ({{v:R11:m3060:marge4}} Go de marge à 4 k). Pour 32 k jetons ou davantage de marge : 10 Go ({{n:R10:ag}} / {{n:R10:ec}} / {{n:R10:gl}}), au prix de
{{pct:R11:R10:gl}} de KL globale pour 1 Go de moins. Vitesse estimée ~{{v:R11:m3060:c}} → ~{{v:R11:m3060:mtp}} jetons/s (RTX 3060), ~{{v:R11:m5070:c}} → ~{{v:R11:m5070:mtp}} (RTX 5070).

**4. Cartes de 8 Go et Mac de 16 Go.** Aucun cœur fidèle ne tient en entier sur 8 Go : ne pas produire de paquet de 6 à 7 Go. Si ces
cartes comptent, la piste est le cœur de 10 ou 11 Go en mode hybride (§ 5), estimé à ~{{v:R10:m3060ti:hc}} jetons/s sur une RTX 3060 Ti (27 avec
V1) : à valider dans le runtime avant d'y compter. Un Mac de 16 Go reçoit le cœur de 10 Go jusqu'à ~{{v:R10:mM4:ctx}} k jetons de contexte,
table PLE sur SSD (~{{v:R10:mM4:c}} → ~{{v:R10:mM4:mtp}} jetons/s estimés).

**Dans tous les cas** : table PLE à 4 bits (3 bits quand la RAM est comptée) ; bloc MTP à 4 bpw et spéculation dans le runtime ;
regroupement des 8 experts d'une couche. Ces deux derniers points pèsent plus sur la vitesse que le choix de la taille.

**Ce choix revient à l'opérateur.** La production des paquets finaux et le portage du runtime relèvent du mandat suivant.

## 8. Ce qui n'a pas été mesuré

* **Aucune vitesse** : le § 6 est un modèle étalonné sur deux points de deux autres modèles ; le rendement et le temps par lancement
  du futur runtime Qwen4 sont inconnus, comme le coût réel d'une passe à 2 jetons.
* **La mémoire réelle** d'un runtime sur chaque machine (§ 5) : les seuils sont des estimations.
* **Aucune tâche d'agent de bout en bout** ; les « appels valides » sont un contrôle de format sur des tâches à un tour.
* **Contexte au-delà de 12 288 jetons** (limite mémoire du graphe de référence sur ce pod) ; l'indexeur QSA reste en BF16.
* **Concurrents** : aucun GGUF Unsloth mesuré sur ce protocole.
* **Table PLE sur SSD** et son format à accès direct ; `embed` en RAM.
* **Tailles intermédiaires** : à interpoler entre deux lignes voisines de la grille.
* **Vision** au-delà de 8 images synthétiques (tour à 5 bpw : KL 0,289 contre 0,281 avec la tour BF16, élève de 11,03 Go).
* **Une seule graine** ; les intervalles ne couvrent que le tirage des fenêtres.
