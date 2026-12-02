# Verdicts des 13 croyances

Le texte de [`CROYANCES.md`](CROYANCES.md) a été commité le 2026-11-24 à 15:32:55Z (commit a39e216 du dépôt de travail), avant toute donnée, et n'a jamais été modifié. Chaque verdict ci-dessous applique **son critère de réfutation tel qu'il est écrit**. Les mesures brutes sont dans [`logs/eval/`](logs/eval/).

**Bilan : 5 confirmées (dont 2 de justesse et 1 seulement à la lettre), 8 réfutées.**

| # | Croyance | Critère | Mesuré | Verdict |
|---|---|---|---|---|
| C1 | Taille du corpus après dédoublonnage | 40–70 % d'uniques ; 0,8–1,5 G bases | 61,7 % ; 1,216 G | **confirmée** |
| C2 | Garde-fou de surapprentissage | < 0,05 en moins de 500 pas et 5 min | pas 510, 3,7 min (contrôle final : pas 480) | **réfutée** de justesse |
| C3 | Perte : vues basse, inédites nettement plus haute | vues 0,25–0,70 ; inédites 0,8–1,4 bit/base ; écart ≥ 0,4 | 0,233 ; 0,349 ; écart 0,116 | **réfutée** sur les 3 volets : le modèle généralise bien mieux que prévu |
| C4 | Pas de codon stop dans les séquences générées | modèle ≥ 95 % ; Markov < 40 % | 94,2 % ; Markov 0,1 % (réel : 98 %) | **réfutée** de justesse |
| C5 | Code mitochondrial des vertébrés (AGA/AGG) | rapport ≥ 5 ; ≥ 50 % du réel en log | 49 ; 50,7 % | **confirmée** de justesse |
| C6 | Ordre d'apprentissage | 4 seuils franchis dans l'ordre KL › période 3 › C4 › C5 | C5 au pas 1 000, avant KL au pas 2 000 | **réfutée** (réserve : suites de N au pas 1 000) |
| C7 | Embeddings de A meilleurs que les 8-mers là où c'est dur | vues : les deux > 97 % ; inédites : A ≥ 8-mers + 3 pts | vues 89,7 / 96,7 ; inédites 59,8 / 83,4 | **réfutée**, largement |
| C8 | B n'écrase pas le plus proche voisin | B ≥ 80 % sur inédites ; écart dans [−1, +5] | 51,6 % contre 83,3 % | **réfutée** (B sous-entraîné, D-012) |
| C9 | « Je ne sais pas » : ADN artificiel | AUROC ≥ 0,999 / 0,98 / 0,90, baseline battue | 1,000 / 0,99999975 / 0,997 (8-mers 0,999 / 0,997 / 0,767) | **confirmée** |
| C10 | Étiquettes de genre échangées | AUROC ≥ 0,95 et ≥ baseline + 0,02 | 0,9497 contre 0,982 | **réfutée** (même B que C8) |
| C11a | Reclassements 2018 → 2026 : lift@500 ≥ 3 | lift ≥ 3 | 1,62 | **réfutée** |
| C11b | … et ≥ 20 % mieux que les 8-mers | gain relatif ≥ +20 % | +50 % (1,62 contre 1,08) | **confirmée à la lettre** : 3 positifs contre 2, IC 95 % bootstrap de la différence [−3 ; +6], **non significatif** |
| C12 | 30 M ≈ 50 M, et 75 M n'apporte rien, à calcul égal | 30 M ≤ +2 % ; 75 M pas mieux que −1 % | 30 M +3,16 % ; 75 M +0,59 % | **réfutée** (par 30 M) |
| C13 | Débit | 100–125 k tok/s | 115 k tok/s, MFU 74,9 % | **confirmée** |

## Ce qui a été changé en cours de route, et ce que cela touche

- **D-012 et D-013, la recette d'entraînement du modèle B.** Elle a été changée **après** les verdicts C8 et C10, qui restent acquis, et **avant** toute mesure de C11.
  - Le choix s'est fait uniquement sur val_vues, et la borne « plus d'expérience après E7 » a été écrite avant de connaître E7.
  - Avec la recette finale, B atteint environ 90 % au genre sur val_vues, contre 52 % au départ. C'est une indication a posteriori, qui ne remplace aucun verdict.
- **C7 a d'abord échoué faute de mémoire**, puis il a été relancé sans changer la mesure.
- **Les scores de C11 ont été gelés par sha256** au commit 6fd6b51 du dépôt de travail, avant la seule lecture de la taxonomie 2026 ([`docs/c11/`](docs/c11/)).
