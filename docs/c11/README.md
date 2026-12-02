# Scores C11, gelés avant la lecture de la taxonomie 2026

- `c11_scores_2018.tsv.gz` : les scores de suspicion des 79 003 espèces d'insectes notées (modèle B hors échantillon, baseline 8-mers, score exploratoire A), calculés par `c11_scores.py`.
- `c11_scores.sha256` : leur empreinte, commitée le 2026-11-26 (commit 6fd6b51 du dépôt de travail) **avant** la seule lecture de la taxonomie 2026.

Pour vérifier :

```bash
gunzip -c docs/c11/c11_scores_2018.tsv.gz > logs/eval/c11_scores.tsv
sha256sum -c docs/c11/c11_scores.sha256      # doit répondre : logs/eval/c11_scores.tsv: OK
```
