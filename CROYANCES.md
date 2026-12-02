# Croyances pré-enregistrées

**Rédigé le 2026-11-24 vers 15h35 UTC, avant le téléchargement de la moindre séquence d'entraînement**, avant toute ligne de code d'entraînement et avant toute mesure de perte. Seules trois mesures préalables existent : l'étude de faisabilité (`JOURNAL.md`, entrées F-1 à F-8), qui a compté les reclassements taxonomiques, compté les séquences disponibles et mesuré le débit GPU. Aucune de ces mesures ne porte sur un modèle entraîné.

Règle du jeu : chaque croyance est chiffrée et réfutable. À la fin, `CROYANCES-VERDICT.md` tranchera chacune avec le chiffre mesuré. Ce fichier ne sera plus modifié après son commit. Toute correction ira dans `CROYANCES-VERDICT.md`, avec sa raison.

Le **pronostic** n'est pas le **critère**. Le critère dit si la croyance tient. Le pronostic mesure de combien je me trompe sur l'ampleur.

---

## Définitions figées (elles valent pour toutes les croyances)

**Corpus.** Base GenBank `nuccore`, Metazoa (`txid33208`), requête COI :
`(COI[gene] OR COX1[gene] OR CO1[gene] OR "cytochrome oxidase subunit 1"[All Fields] OR "cytochrome c oxidase subunit I"[All Fields])`,
avec une date de publication `1980/01/01:2018/12/01[PDAT]` et une longueur `400:2000[SLEN]`. Au moment de la faisabilité, cela fait 3 117 091 enregistrements.

**Coupure temporelle (anti-fuite).** Aucune donnée publiée après le 2018-12-01 n'entre dans l'entraînement, l'étiquetage ou le choix d'hyperparamètres :
- la taxonomie utilisée est **uniquement** le taxdump NCBI du 2018-12-01 ;
- un enregistrement dont le taxid n'existe pas dans ce taxdump est exclu ;
- la taxonomie 2026-11-01 ne sert **qu'à** la croyance C11, et seulement à la toute fin.

**Unité.** Un token correspond à une base. Le vocabulaire contient A, C, G, T, N, les 11 autres codes IUPAC et les tokens spéciaux. Pas de codon, pas de BPE.

**Doublons.** Les séquences strictement identiques sont fusionnées avant tout découpage.

**Découpage (split) — par espèce, jamais par séquence.** C'est l'équivalent du « par partie, jamais par token » de Philidor.
- `val_inedites` : 5 % des espèces, tirées au hasard (graine 1234), **avec toutes leurs séquences**. Ces espèces sont absentes de l'entraînement, mais leur genre y est présent.
- `val_vues` : 2 % des séquences uniques des autres espèces.
- Comme les doublons sont fusionnés, aucune séquence identique ne peut se trouver des deux côtés.

**Modèle A.** Modèle génératif, **sans aucune étiquette**, qui prédit la base suivante.

**Modèle B.** Modèle A ré-entraîné à produire, après la séquence, les tokens ordre › famille › genre de 2018.

**Mesure de la perte.** En bits par base, contexte de 1024 bases.

**Baseline triviale.** On ne s'autorise aucune affirmation sans elle. C'est le plus proche voisin par distance de k-mers (k = 8) : sur le profil de k-mers pour l'embedding, et sur l'étiquette du voisin pour l'identification. Pour la génération, c'est une chaîne de Markov d'ordre 5 entraînée sur le même corpus.

**Base d'évaluation du test rétrospectif (C11).**
- **Espèces éligibles** : espèces d'insectes (`txid50557`) au nom binomial strict dans le taxdump 2018, ayant au moins une séquence dans le corpus.
- **Positif** : le taxid du genre a changé entre les taxdumps 2018-12-01 et 2026-11-01 (en suivant `merged.dmp`), **à l'exclusion** de deux cas :
  - le renommage d'un genre entier (même taxid de genre) ;
  - le déplacement d'un genre en bloc (au moins 80 % des espèces du genre 2018 partent vers le même nouveau genre).
- Les espèces disparues entre les deux dates sont retirées.
- **Score de suspicion** calculé **hors échantillon** : l'étiquette d'une espèce n'est jamais vue par le modèle qui la note, grâce à une validation croisée en 5 plis par espèce. Sans cela, le modèle aurait appris l'étiquette 2018 et n'aurait rien à signaler.
- **Métriques** :
  - **lift@500** : taux de positifs dans les 500 espèces les plus suspectes, divisé par le taux de positifs parmi les éligibles ;
  - la précision moyenne (*average precision*), en complément.

---

## C1 — Après déduplication, il reste entre 40 % et 70 % des séquences

**Prédiction.** La part de séquences uniques (après fusion des doublons stricts) est comprise entre 40 et 70 % du brut. Le volume de bases uniques est compris entre 0,8 et 1,5 G.

**Pronostic.** 55 % et 1,1 G de bases.

**Pourquoi je le crois.** Les projets de code-barres séquencent des dizaines de spécimens par espèce, et l'haplotype majoritaire revient souvent à l'identique. Mais les séquences ont des longueurs et des bornes différentes : deux spécimens identiques sur 658 bases, mais coupés différemment, ne sont pas des doublons stricts. Cela limite la déduplication.

**Réfutée si.** Moins de 40 % ou plus de 70 % de séquences uniques.

---

## C2 — Le garde-fou de surapprentissage passe en moins de 500 pas

**Prédiction.** Sur 100 séquences, le modèle de 50 M fait descendre la perte d'entraînement sous 0,05 nat par token en moins de 500 pas, et en moins de 5 minutes.

**Pourquoi.** Philidor l'a fait en 270 pas sur 100 parties. Les séquences sont plus longues (environ 650 tokens contre 80), mais l'alphabet est minuscule.

**Réfutée si.** Plus de 500 pas, ou un plateau au-dessus de 0,05. Dans ce cas, il y a un bug, et je ne lance pas le run principal.

---

## C3 — La perte sera très basse sur les espèces vues, et nettement plus haute sur les inédites

**Prédiction.**
- `val_vues` : entre 0,25 et 0,70 bit par base.
- `val_inedites` : entre 0,8 et 1,4 bit par base.
- L'écart entre les deux est d'au moins 0,4 bit.

**Pronostic.** 0,45 et 1,05 bit.

**Pourquoi.** L'entropie brute du COI est proche de 1,9 bit par base. Mais après une centaine de bases, le modèle a « reconnu » la lignée et peut recopier ce qu'il a déjà vu d'espèces très proches. Sur une espèce inédite, environ 10 % des positions divergent du plus proche parent connu : le modèle doit alors réellement prédire, en s'appuyant sur ce qu'il sait du gène (3ᵉ position des codons, contraintes protéiques).

**Réfutée si.** L'une des deux valeurs sort de son intervalle, ou l'écart est inférieur à 0,4 bit.

---

## C4 — Il produit des séquences sans codon stop, ce que la chaîne de Markov ne sait pas faire

**Prédiction.** On génère librement 2 000 séquences d'au moins 500 bases, à une température de 1,0 et sans aucune contrainte. Au moins **95 %** d'entre elles possèdent un cadre de lecture sans codon stop (TAA, TAG, ni AGA ni AGG si la séquence est identifiée comme vertébrée). La chaîne de Markov d'ordre 5 fait **moins de 40 %**.

**Pronostic.** 98,5 % pour le modèle, 15 % pour Markov.

**Pourquoi.** C'est l'équivalent exact des coups légaux de Philidor. Une contrainte de lecture par triplets sur 650 bases dépasse la portée d'une chaîne d'ordre 5, qui ne voit que 5 bases en arrière et ne peut pas tenir un cadre de lecture sur 200 codons.

**Réfutée si.** Le modèle fait moins de 95 %, ou Markov fait 40 % ou plus (le test ne discriminerait alors rien).

---

## C5 — Il a compris que le code génétique dépend de la lignée

**Prédiction.** On amorce la génération avec les 150 premières bases de séquences réelles, puis on mesure la fréquence des codons AGA et AGG dans le cadre de lecture des 300 bases suivantes. Avec une amorce de vertébré, cette fréquence est **au moins 5 fois plus faible** qu'avec une amorce d'insecte. Le rapport mesuré sur les séquences réelles sert de référence. Le modèle retrouve au moins 50 % de ce rapport réel (en échelle logarithmique).

**Pronostic.** Un rapport supérieur ou égal à 20.

**Pourquoi.** Dans les mitochondries des vertébrés, AGA et AGG sont des codons stop, ou en tout cas absents du COI. Chez les insectes, ils codent la sérine. Le modèle n'a jamais reçu l'information « vertébré » : il doit l'inférer de l'amorce, puis changer de règle.

**Réfutée si.** Le rapport est inférieur à 5, ou la reproduction du rapport réel est inférieure à 50 %.

---

## C6 — L'ordre d'apprentissage : composition, puis rythme des codons, puis interdits, puis dépendance à la lignée

**Prédiction.** Sur les instantanés pris tous les 1 000 pas, les quatre seuils suivants sont franchis **dans cet ordre** :
1. la divergence de Kullback–Leibler (KL) entre la composition en bases générée et la composition réelle passe sous 0,01 ;
2. le contraste de variabilité « 3ᵉ position contre 1ʳᵉ et 2ᵉ position » atteint 80 % de sa valeur réelle ;
3. le taux de C4 atteint 90 % ;
4. le rapport de C5 dépasse 5.

**Pourquoi.** C'est du plus local au plus abstrait. Comme pour Philidor (déplacements des pièces, puis échec, puis roque), la statistique de surface vient avant la règle qui demande de tenir un état, ici le cadre de lecture.

**Réfutée si.** Deux de ces seuils sont franchis dans l'ordre inverse, sur deux instantanés distincts.

---

## C7 — Sans étiquettes, il range les espèces mieux que les k-mers, mais seulement là où c'est difficile

**Prédiction.** On classe par plus proche voisin, au rang du genre, avec les embeddings moyennés du modèle A, et on compare aux profils de 8-mers :
- sur `val_vues`, les deux dépassent 97 %, avec un écart inférieur à 1 point ;
- sur `val_inedites`, le modèle A bat les 8-mers d'**au moins 3 points**.

**Pronostic.** `val_inedites` : 8-mers à 78 %, modèle A à 84 %.

**Pourquoi.** Sur les espèces vues, presque n'importe quelle mesure de similarité trouve un parent identique à 99 %. Sur les inédites, il faut savoir quelles différences comptent. Une mutation à la 3ᵉ position, souvent silencieuse, compte moins qu'un changement d'acide aminé. Les k-mers les traitent pareil. Le modèle, lui, a appris la différence en prédisant.

**Réfutée si.** L'écart sur `val_inedites` est inférieur à 3 points.

---

## C8 — L'identification (modèle B) n'écrasera pas le plus proche voisin

**Prédiction.** Exactitude au rang du genre :
- `val_vues` : au moins 98 % pour le modèle B ;
- `val_inedites` : au moins 80 % pour le modèle B ;
- par rapport au plus proche voisin par 8-mers, l'écart sur `val_inedites` est compris entre −1 et +5 points.

**Pronostic.** B à 86 %, 8-mers à 82 %.

**Pourquoi.** L'identification par code-barres est un problème que les méthodes de plus proche voisin résolvent déjà bien. C'est leur raison d'être. Je m'attends à un gain modeste, pas à une révolution. L'écrire maintenant m'interdit d'enjoliver ensuite.

**Réfutée si.** B est sous 80 % sur `val_inedites`, ou l'écart sort de l'intervalle [−1, +5].

---

## C9 — Il sait dire « je ne sais pas »

**Prédiction.** On utilise comme score la perte moyenne par base du modèle A, sur 2 000 séquences de chaque type :
- séquences aléatoires de même composition : AUROC d'au moins 0,999 contre `val_inedites` (ce test est trivial, mais obligatoire) ;
- séquences **mélangées par codon** (même composition de codons, ordre détruit) : AUROC d'au moins 0,98 ;
- séquences **mutées** avec 5 % d'insertions ou de délétions isolées (le décalage de cadre typique des pseudogènes) : AUROC d'au moins 0,90.

La baseline des 8-mers (distance au plus proche voisin) fait moins bien que le modèle A sur les deux derniers tests.

**Pronostic.** 1,000, 0,995 et 0,93.

**Réfutée si.** L'un des trois tests passe sous son seuil, ou la baseline fait aussi bien ou mieux sur les deux derniers.

---

## C10 — Il repère les étiquettes échangées

**Prédiction.** Dans `val_vues`, on échange l'étiquette de genre de 2 % des séquences, en tirant un autre genre de la même famille, ce qui est volontairement le cas difficile. Le score « probabilité que le modèle B attribue à l'étiquette annoncée » détecte les échanges avec une **AUROC d'au moins 0,95**. Il dépasse la baseline des 8-mers (« le genre du voisin diffère de l'étiquette ») d'au moins 0,02.

**Pronostic.** 0,975 pour B, 0,94 pour les 8-mers.

**Réfutée si.** B est sous 0,95, ou l'écart avec la baseline est inférieur à 0,02.

---

## C11 — Le pari central : il avait repéré en 2018 des espèces que les taxonomistes ont reclassées depuis

**Prédiction (avec les définitions figées en tête de fichier).**
- **(a)** Le lift@500 du modèle est **au moins égal à 3**. Autrement dit, parmi ses 500 espèces les plus suspectes, il y a au moins 3 fois plus de reclassements réels que dans un tirage au hasard.
- **(b)** Ce lift dépasse celui de la baseline des 8-mers d'**au moins 20 %** (en relatif).

**Pronostic.** Lift de 4,5 pour le modèle, de 3,8 pour la baseline. Je crois donc que (a) tiendra, et je mets (b) à environ une chance sur deux.

**Pourquoi.** Beaucoup de reclassements récents ont été motivés par des analyses moléculaires, souvent avec le COI lui-même. Le signal est donc présent dans les données de 2018, et une méthode triviale en captera une bonne partie. Ce qui reste à prouver, c'est que le modèle apporte **plus** que la similarité brute. C'est une hypothèse, pas une certitude.

**Ce qui me ferait douter.** Une bonne partie des reclassements repose sur la morphologie ou sur d'autres gènes. Et 57 % des espèces reclassées n'ont qu'une ou deux séquences avant 2019. Le signal peut être trop mince.

**Réfutée si.** (a) Lift inférieur à 3. (b) Écart inférieur à 20 %. Les deux parties sont tranchées séparément.

---

## C12 — 30 M fera presque aussi bien que 50 M, et 75 M n'apportera presque rien

**Prédiction.** À budget de calcul égal à celui du run principal (environ 4 h sur la 3090 à 280 W) :
- la perte de 30 M sur `val_inedites` est au plus 2 % au-dessus de celle de 50 M ;
- celle de 75 M est au plus 1 % en dessous.

**Pronostic.** +1,2 % pour 30 M, −0,4 % pour 75 M.

**Pourquoi.** La règle de Chinchilla (20 tokens par paramètre) placerait l'optimum vers 65 M à ce budget. Mais elle a été mesurée sur du texte. L'ADN de code-barres est extrêmement redondant, ce qui donne moins d'information nouvelle par token. Je parie que cela déplace l'optimum vers les petits modèles.

**Réfutée si.** 30 M fait plus de 2 % moins bien, ou 75 M fait plus de 1 % mieux.

---

## C13 — Le débit tiendra la prévision du banc d'essai

**Prédiction.** Le run principal de 50 M tient entre 100 et 125 k tokens/s en régime établi. Le banc d'essai à vide mesurait 116 k tokens/s.

**Réfutée si.** Le débit sort de cet intervalle. Dans ce cas, le chargement des données ou le remplissage (padding) des séquences de longueurs variables coûte plus que prévu.
