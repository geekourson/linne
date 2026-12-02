# Décisions structurantes

Chaque entrée donne le problème, les options, le choix, la raison et le coût accepté.

---

## D-001 — Le domaine : un auditeur de code-barres ADN

**Problème.** Appliquer la démarche de Philidor (un modèle de zéro, des règles jamais données, des mesures honnêtes) à un domaine **utile à des chercheurs**, comme Curvy l'est pour les maths.

**Options étudiées le 2026-11-24.**
- Formule en image vers LaTeX.
- Intégration symbolique.
- Référence bibliographique vers BibTeX.
- Code-barres ADN.
- Molécules : écartées à la demande de l'utilisateur.

**Retenu.** Le code-barres COI. Le modèle identifie, dit « je ne sais pas », signale les séquences douteuses et les étiquettes suspectes. Le test phare est rétrospectif : 2018 contre 2026.

**Raison.**
- Il existe une vérification automatique, comme la légalité des coups.
- Il existe un besoin réel : les erreurs d'étiquetage dans BOLD et GenBank.
- Il existe un test rétrospectif possible, ce que l'étude de faisabilité F-1 à F-6 a vérifié.

**Coût accepté.**
- Le public est plus étroit que pour Philidor.
- La nouveauté face à BarcodeBERT et BIOSCAN est limitée à la méthode (de zéro, une seule carte grand public, croyances pré-enregistrées) et au test rétrospectif.

---

## D-002 — Le nom : Linné

Carl von Linné (1707-1778) a fondé la classification binomiale des espèces. Philidor portait le nom d'un joueur d'échecs. Linné porte celui du père de la nomenclature, qui est précisément ce que le modèle audite.

---

## D-003 — Le GPU : la 3090 seule, masquée par son nom, puissance laissée à 280 W

**Problème.** La 3060 sert en production : `lichess-bot` (philidor-142M) et `curvy-demo` y tournent, avec 97 % d'utilisation constatés le 2026-11-24.

**Retenu.**
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` et `CUDA_VISIBLE_DEVICES=1`.
- Un `assert "3090" in torch.cuda.get_device_name(0)` dans chaque script.
- La limite de 280 W est laissée telle quelle : c'est un bridage volontaire pour l'onduleur, noté à la restauration du 2026-08-28.

**Coût.**
- Pas d'évaluation en parallèle sur la seconde carte, contrairement à Philidor : les évaluations se feront entre les runs, ou sur des instantanés après coup.
- La puissance est inférieure à la valeur par défaut de 420 W. Le débit mesuré reste à environ 47 TFLOPs effectifs, voir F-8.

---

## D-004 — Le stockage : données sur le NVMe

Le disque système est rempli à 93 % (7,8 Go libres). Les données, les checkpoints et les runs vont dans `/mnt/ia-data/fine-tuning/linne/`, avec des liens symboliques `data`, `checkpoints` et `runs` dans le dépôt. Ce dossier n'est pas versionné.

---

## D-005 — La tokenisation : une base par token

**Options.**
1. Une base par token.
2. Un codon (3 bases) par token.
3. Le BPE.
4. Les k-mers chevauchants (comme DNABERT).

**Retenu.** L'option 1.

**Raison.**
- L'option 2 **donne** au modèle le cadre de lecture, c'est-à-dire la réponse à C4 et C6.
- L'option 3 découpe à des frontières qui ignorent les codons, et rend illisible ce que le modèle a appris.
- L'option 4 multiplie le vocabulaire et laisse fuir les tokens voisins.

L'option 1 est l'équivalent de « un coup = un token » de Philidor : l'unité naturelle et indivisible du domaine.

**Coût.** Des séquences de 650 tokens au lieu de 220. L'attention coûte plus cher, ce qui est mesuré et accepté (F-8).

---

## D-006 — Entraîner sur tous les animaux, tester sur les insectes

**Retenu.** Le corpus couvre Metazoa (3,1 M de séquences). Le test rétrospectif C11 est restreint aux insectes.

**Raison.**
- Les codes génétiques mitochondriaux diffèrent entre vertébrés et invertébrés. C'est la seule façon de poser C5.
- Plus de diversité aide la généralisation.
- Les insectes représentent 72 % du corpus : le test rétrospectif garde sa puissance.

---

## D-007 — La taille : 50 M d'abord, puis 30 M et 75 M au même budget

**Problème.** L'utilisateur veut une taille justifiée, pas choisie arbitrairement. Mais aucune loi d'échelle n'a été mesurée pour l'ADN de code-barres.

**Options.**
1. Appliquer Chinchilla tel quel, soit environ 65 M à 4 h.
2. Mesurer d'abord des courbes iso-FLOP, environ 5 h de GPU.
3. Décider tout de suite au centre de l'intervalle plausible, puis encadrer au même budget réel.

**Retenu.** L'option 3, sur décision de l'utilisateur. Configuration de 16 couches × 512, 8 têtes et un MLP de 1408 (49,8 M), avec un run principal d'environ 4 h. Ensuite, 10 couches × 512 (31,1 M) et 16 couches × 640 (79,3 M) au même nombre de FLOPs.

**Raison.**
- L'intervalle pronostiqué pour l'optimum va de 25 à 60 M (C12).
- Chinchilla donne 45 M à 2 h et 65 M à 4 h. Le point de départ le moins risqué est au centre.
- Encadrer au budget réel donne trois points de la vraie courbe, sans extrapolation.

**Coût.** Deux runs supplémentaires d'environ 4 h. Si 30 M est équivalent, c'est lui qui sera publié.

---

## D-008 — Les séquences dont le taxon est postérieur à 2018 sont gardées sans étiquette

**Problème.** Environ 11,6 % des enregistrements (mesure sur l'échantillon) portent un taxid absent du taxdump 2018.

**Options.**
1. Les exclure.
2. Les étiqueter avec leur ancêtre de 2026 qui existait déjà en 2018.
3. Les garder sans étiquette.

**Retenu.** L'option 3.

**Raison.**
- L'option 2 est une fuite : placer en 2018 une espèce décrite en 2021, c'est utiliser le travail des taxonomistes de 2021.
- L'option 1 jette des séquences légitimement publiées avant la coupure.
- La séquence seule ne contient aucune information postérieure à 2018. Le modèle A peut donc l'utiliser.

**Coût.** Une partie du corpus n'est pas utilisable pour le modèle B.

**Limite connue.** Le filtre `[PDAT]` porte sur la date de publication. Une séquence publiée avant 2019 mais **corrigée** ensuite (version `.2` ou plus) est téléchargée dans sa version actuelle. La part de ces cas sera mesurée sur le corpus complet.

---

## D-009 — Le téléchargement complet se fait en heures creuses NCBI

NCBI demande que les gros volumes passent entre 21h et 5h, heure de l'Est américain. Le corpus complet représente environ 625 requêtes efetch, pour environ 3,6 h. Il est programmé le 2026-11-25 à 02:00 UTC par un minuteur systemd utilisateur. Une seule requête à la fois, `tool=linne`, et aucune adresse e-mail transmise.

**Coût.** Environ 10 h d'attente, mises à profit pour écrire et tester tout le reste du pipeline sur l'échantillon.

---

## D-010 — Le code d'entraînement est repris de Philidor, sans changement d'architecture

`model.py` et `train.py` ont été copiés depuis `~/philidor`. Les seules différences sont celles listées en tête de chaque fichier : uint8, deux jeux de validation, surapprentissage sur des séquences, masquage du GPU, valeurs par défaut (contexte de 1024, batch de 48 × 1024 = 49 152 tokens par pas, soit le même nombre que Philidor).

**Raison.** Sur un code déjà validé (Philidor, 98 % de coups légaux), chaque changement est un risque de bug. Et « même code, autre domaine » fait partie du récit.

---

## D-011 — Téléchargement lancé en heures pleines, sur décision de l'utilisateur (remplace D-009)

**Date.** 2026-11-24T16:48:00Z.

**Problème.** D-009 repoussait le téléchargement à 02:00 UTC, soit environ 10 h d'attente.

**Décision de l'utilisateur.** « Lance maintenant ».

**Ce qui limite la charge.** Une seule requête à la fois, environ 0,05 requête par seconde (60 fois sous la limite de 3 par seconde), et des pauses de 0,4 s entre les lots.

**Écart accepté.** La consigne de NCBI pour les gros volumes (heures creuses) n'est pas respectée à la lettre.

**Risque.** Un blocage temporaire de l'adresse IP. Le téléchargeur reprend lot par lot, donc rien n'est perdu.

---

## D-012 — Le budget d'entraînement du modèle B est revu avant les plis de C11

**Date.** 2026-11-25T04:13Z. La chaîne d'évaluation est arrêtée pendant l'entraînement de `b_pli0`, au pas 400 environ.

**Constat (commandes 0040 et 0041).**
- B principal, entraîné 12 000 pas × 24 séquences (288 000 exemples), n'atteint que 52 % d'exactitude au genre. Le plus proche voisin par 8-mers fait 97 % sur val_vues et 83 % sur val_inedites.
- L'ensemble d'entraînement compte 1,12 M séquences et 41 299 genres. Le genre médian n'a que 4 séquences.
- B a donc vu en moyenne 7 exemples par genre, et beaucoup de genres jamais. La courbe montait encore : 0,30 puis 0,42, 0,48 et 0,53 aux pas 3 000, 6 000, 9 000 et 12 000.
- Le budget de 12 000 pas avait été fixé sur l'échantillon de 20 000 séquences, où il représentait de nombreuses époques. À pleine échelle, il en représente un quart. C'est mon erreur de dimensionnement, pas une limite mesurée du modèle.

**Décision.**
1. **Les verdicts C8 et C10 restent ceux de la recette d'origine**, telle qu'elle a tourné : réfutées toutes les deux. Toute mesure sur un B mieux entraîné sera rapportée à part, comme analyse a posteriori, et ne remplacera jamais ces verdicts.
2. **C11 n'a encore rien mesuré.** Aucun score n'a été calculé et la taxonomie 2026 n'a pas été lue. Je peux donc changer la recette des B_k avant la mesure, à condition de l'écrire maintenant. La nouvelle recette sera choisie sur val_vues uniquement (exactitude au genre de l'entraînement), jamais sur une donnée de C11.
3. Pour choisir la recette, deux expériences courtes de 15 min chacune, à temps de calcul égal, comparées à la courbe d'origine :
   - E1 : `torch.compile`, lot de 48, lr des têtes et embeddings de taxons ×10 ;
   - E2 : la même chose, avec les 12 couches basses gelées et les taxons injectés à la couche 12, ce qui divise environ par 2 le coût d'un pas.
4. Les options sont ajoutées à `entrainer_b.py` et désactivées par défaut. La recette d'origine reste reproductible à l'identique.

**C7** a échoué faute de mémoire (0038) : la matrice de similarité de 4 096 requêtes × 1,33 M références fait 20 Go. Je le relance avec des lots de requêtes plus petits et en sauvegardant les embeddings. La mesure est inchangée.

**Résultat des expériences (commandes 0043 à 0045) et recette retenue.** Mesures sur val_vues, 4 000 séquences.

| recette | vitesse | genre après ~15 min |
|---|---|---|
| d'origine | 66 séq/s | ~0,26 (0,295 à 1 086 s) |
| E1 : compilé, lot 48, lr taxons ×10 | 112 séq/s | 0,329 |
| E2 : la même chose avec 12 couches gelées | 228 séq/s | **0,362** |

- **E2 est retenue.** Elle apprend un peu moins par pas que E1, mais va 2 fois plus vite.
- Contrôle 0045 : `b_exp2.pt`, relu par `charger_b`, fait 0,388 sur 510 autres séquences de val_vues. La relecture fonctionne.
- Avec la recette d'origine, chaque doublement du nombre d'exemples vus ajoutait environ 11 points. Le budget retenu est de 3 époques, avec un plafond de 5 séquences par espèce (775 997 séquences, soit plus de genres rares par unité de temps) : 48 500 pas × 48, environ 2,8 h par B_k.
- **B principal n'est pas ré-entraîné.** C8 et C10 sont acquises, et la validation des B_k suffit à documenter ce que vaut un B bien entraîné.
- Nouvelle chaîne, `scripts/chaine_d012.sh` : les 5 B_k, les scores C11, C7 corrigé, les instantanés de C6, puis C12.
- Le `b_pli0.pt` partiel de la recette d'origine (0042) est déplacé dans `checkpoints/exp/`.

---

## D-013 — Le modèle B plafonne sur les genres rares : diagnostic, puis softmax hiérarchique ou lots équilibrés

**Date.** 2026-11-25T10:25Z. La chaîne de reprise est arrêtée juste après `b_pli0`.

**Constat (0046).** Avec la recette D-012, `b_pli0` plafonne à environ 0,57 sur val_vues : 0,550, 0,544, 0,570, 0,566 et 0,569 aux pas 32 000, 36 000, 44 000, 48 000 et 48 500. Mon extrapolation (« +11 points par doublement ») était fausse.

**Diagnostic (0048 et 0049, `scripts/diag_b.py`).**

| séquences du genre à l'entraînement | exactitude sur l'entraînement de B | exactitude sur val_vues |
|---|---|---|
| 1 | 0 % | 0 % |
| 2 à 4 | 0 % | 0 % |
| 5 à 19 | 5,8 % | 3,3 % |
| 20 à 99 | 47,7 % | 46,6 % |
| 100 et plus | 98,1 % | 96,7 % |

- Ensemble : 51,6 % sur l'entraînement, 56,8 % sur val_vues.
- La norme médiane des lignes de la tête « genre » ne dépend presque pas de la fréquence du genre (de 1,00 à 1,14).

**Lecture.**
- C'est un **défaut d'optimisation**, pas de généralisation : B rate les genres rares sur ses propres exemples d'entraînement, vus 3 fois.
- Les poids des genres rares ne sont pas écrasés par le weight decay : mon hypothèse d'avant le diagnostic est donc fausse.
- Mécanisme le plus probable : la longue traîne du softmax sur 39 000 classes. À chaque pas, toutes les classes absentes du lot reçoivent un gradient vers le bas. Un genre rare ne reçoit un gradient vers le haut que 3 fois en tout.

**Corrections testées.** Mêmes conditions que E2 (15 min), diagnostic identique, et `b_exp2` mesuré comme référence à temps égal.
- E5 : softmax hiérarchique. La famille n'est choisie que parmi celles de l'ordre donné, et le genre parmi ceux de la famille donnée. C'est la définition même de B (« ordre › famille › genre ») : le genre n'est plus en concurrence qu'avec les genres de sa famille.
- E6 : E5 plus des lots tirés uniformément par genre.
- **Critère de choix, fixé avant les résultats** : l'exactitude d'entraînement sur les genres de 2 à 19 séquences, puis l'exactitude globale sur val_vues. Aucune donnée de C11 n'intervient.

**C11** n'a toujours rien mesuré, et la taxonomie 2026 n'a pas été lue. `b_pli0.pt` (recette D-012) est déplacé dans `checkpoints/exp/` et ne sera pas utilisé pour C11.

**Résultats de E5 et E6 (0050 à 0054)**, diagnostic à 15 min. L'ensemble est mesuré sur val_vues ; les genres de 2 à 19 séquences le sont sur l'entraînement.

| | ensemble | genres de 2 à 4 seq. | genres de 5 à 19 | genres de 20 à 99 | genres de 100 et plus |
|---|---|---|---|---|---|
| E2 (référence) | 0,362 | 0 | 0,009 | 0,061 | 0,579 |
| E5 : hiérarchique | **0,393** | 0,015 | 0,026 | 0,154 | 0,753 |
| E6 : E5 + équilibré | 0,059 | 0,106 | 0,083 | 0,064 | 0,031 |

- Le softmax hiérarchique de E5 améliore tout, mais modestement. Les lots équilibrés de E6 effondrent l'ensemble, faute de voir assez les genres fréquents : rejeté.
- Le fond du problème reste là : une tête apprise par gradient à partir de quelques exemples par genre.

**Dernier essai, E7, et borne fixée maintenant.** E5, plus des têtes initialisées par des prototypes : la direction moyenne des états cachés des séquences de chaque classe, au plus 5 par genre, à l'échelle 20 / norme médiane de h. On mesure aussi E7-0, les prototypes seuls, sans entraînement. **Après E7, plus aucune expérience sur B** : la meilleure recette entre E5 et E7, selon le critère déjà fixé, part pour les 5 plis, quelle que soit sa qualité absolue. Si B reste sous les 8-mers, c'est un résultat de C11, à rapporter tel quel.

**Résultat de E7 (0055 à 0058) et recette finale des B_k.**

| | ensemble (val_vues) | genres de 2 à 4 seq. | 5 à 19 | 20 à 99 | 100 et plus |
|---|---|---|---|---|---|
| E5 | 0,393 | 0,015 | 0,026 | 0,154 | 0,753 |
| **E7 : E5 + prototypes** | **0,430** | 0,015 | 0,037 | 0,223 | 0,802 |
| E7-0 : prototypes seuls | 0,001 | — | — | — | — |

- **E7 est retenue** selon le critère fixé : elle est meilleure ou égale partout.
- Les prototypes seuls (E7-0) ne valent rien : la perte sur l'ordre vaut 6,16 nats, soit presque l'uniforme sur 508 ordres (6,23). C'est très probablement parce que je n'ai pas centré les états cachés avant de les moyenner. S'ils partagent une grande direction commune, tous les cosinus se ressemblent et l'échelle de 20 ne les sépare pas. Une erreur dans l'ordre choisi glouton fausse ensuite le masque de la famille, puis celui du genre. Les prototypes servent quand même de bon point de départ à l'entraînement.
- **Comme je l'ai écrit avant E7, j'arrête là les expériences sur B.** Les prototypes centrés seraient l'essai suivant naturel. Je le note comme piste non testée, et je ne le fais pas : chaque essai de plus rapprocherait le choix de la recette d'une recherche au hasard.
- Chaîne `scripts/chaine_d013.sh` : les 5 B_k (48 500 pas plus environ 10 min de prototypes, soit environ 3 h chacun), puis les scores C11, C7, C6 et C12.

## D-014 — Service de démonstration, après la clôture

**Date.** 2026-12-02. **Demande de l'utilisateur** : une page HTML pour utiliser le modèle, « comme pour Curvy ». La page vit sur le blog, et elle appelle un service d'inférence hébergé sur ia-server.

**Ce n'est pas une mesure.** Aucune croyance n'est rouverte, et aucun chiffre de la démo ne remplace un verdict.

**Choix.**
- **Le modèle B servi est `b_pli1`.** C'est un des 5 B_k de C11, avec la recette D-013. Il n'a jamais vu les espèces d'insectes du pli 1, dont *Cuvierina pacifica* et *C. cancapae*. L'exemple phare reste donc hors échantillon, comme dans C11. Ce choix est annoncé sur la page : choisir le pli pour l'exemple est une mise en scène, et elle doit se voir.
- **La méthode simple est montrée à côté.** Il s'agit du plus proche voisin par 8-mers, sur une séquence par espèce (la plus longue de l'entraînement), **sans les espèces du pli 1**. Les deux méthodes ont donc vu exactement les mêmes espèces. Elle est montrée parce qu'elle est meilleure en moyenne pour identifier (C7, C8) : la cacher serait malhonnête.
- **Le score de suspicion est le même que dans C11** : −log P(ordre, famille, genre annoncés | séquence). Il est situé parmi les 68 673 espèces du fichier gelé `docs/c11/c11_scores_2018.tsv.gz`.
- **« Je ne sais pas » repose sur la perte de A** (C9), comparée à 3 000 vrais COI d'espèces inédites et aux mêmes séquences abîmées. Les seuils sont fixés sur les vrais COI : 5 % et 0,5 % des plus surprenants.
- **Le service tourne sur le CPU seulement.** La 3060 est en production, et la 3090 est la carte d'entraînement. Une analyse prend environ 0,7 s.
- **Sécurité, comme Curvy.**
  - Le service est écrit avec la bibliothèque standard seulement et n'écoute que sur la boucle locale. Le Funnel Tailscale l'expose sous le chemin `/linne`.
  - CORS est limité à https://www.billygirboux.fr.
  - Le débit est limité par adresse et globalement, et le corps des requêtes ne dépasse pas 20 Ko.
  - Le service n'écrit rien sur disque, et aucune séquence n'est journalisée.

**Fichiers.**
- `scripts/preparer_demo.py` : les ressources, dans `demo/ressources` qui renvoie vers le NVMe.
- `demo/serveur.py` : le service.
- `demo/linne-demo.service` : l'unité systemd utilisateur.
- `demo/PROMPT-PAGE-BLOG.md` : le prompt pour créer la page du blog.
