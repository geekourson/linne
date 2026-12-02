# Linné

**English** · [Français](#linne-fr)

A language model trained from scratch on **DNA barcodes**, the COI gene, that is **never given a single rule of biology**.

It reads letters, A, C, G, T, one at a time, and its only task is to guess the next one. It never learns what a gene, a codon or a protein is, nor that insects and vertebrates exist. Then we ask it what it inferred on its own. And we ask whether, given only what was known in 2018, it could have flagged the species that taxonomists have reclassified since.

```
0.35 bit/base   to predict the DNA of 17,576 species it has never seen (I predicted 3× more)
94 %            of its freely generated sequences are readable genes (Markov chain: 0.1 %)
0.997           AUROC to detect damaged DNA (8-mer nearest neighbour: 0.767)
51 M            parameters, trained from scratch in 4 h 14 on a single RTX 3090 capped at 280 W
5 / 13          pre-registered beliefs confirmed, 8 refuted
```

**[Read the full article and try the demo](https://www.billygirboux.fr/linne)** (in French): the story of the project, the 13 predictions written before the first piece of data, and the mistakes. The demo audits your own COI sequences.

> Code comments and project logs are in French. This README covers what you need to reproduce the experiment.

---

## The trained models

| Model | Content |
|---|---|
| [linne-50m](https://huggingface.co/billygeekourson/linne-50m) | model A, generative, no labels; loads as a standard `LlamaForCausalLM` |
| [linne-b-50m](https://huggingface.co/billygeekourson/linne-b-50m) | the five model B of the retrospective test (order › family › genus, label audit) |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("billygeekourson/linne-50m")
model = AutoModelForCausalLM.from_pretrained("billygeekourson/linne-50m")
ids = tok("ACTTTATATTTTATTTTTGGAGCATGAGCAGG", return_tensors="pt").input_ids
print(tok.decode(model.generate(ids, max_new_tokens=650, do_sample=True, top_k=0, eos_token_id=2,
                                pad_token_id=0)[0], skip_special_tokens=True))
```


## The method: write the beliefs first

Before the first sequence was downloaded, I committed [`CROYANCES.md`](CROYANCES.md): **13 numbered, falsifiable predictions**, each with its refutation criterion, on 2026-11-24 at 15:32:55 UTC. The file was never modified afterwards and is reproduced here as is.

The verdicts, each applying its criterion as written, are in [`CROYANCES-VERDICT.md`](CROYANCES-VERDICT.md). The design choices are in [`DECISIONS.md`](DECISIONS.md), and the raw measurements in [`logs/eval/`](logs/eval/).

## The flagship test: 2018 against 2026

NCBI archives its whole taxonomy every month. The model only ever saw DNA published before **2018-12-01** and the taxonomy of that date. Five cross-validated models scored 68,673 insect species they had never seen. The scores were frozen by a **sha256 committed before** the 2026 taxonomy was read, once, by [`c11_verdict.py`](c11_verdict.py).

| | positives in the top 500 | lift@500 | AUROC |
|---|---|---|---|
| model B | 3 | 1.62 | 0.624 |
| 8-mer nearest neighbour | 2 | 1.08 | 0.603 |
| random | 1.86 | 1 | 0.5 |

- The signal is real but weak, and the gap with the simple method is **not significant**: bootstrap 95 % CI of [−3, +6] positives.
- The striking case: *Cuvierina pacifica* and *C. cancapae*, two marine snails (pteropods) that the 2018 NCBI taxonomy filed among the ground beetles (*Carabus*). The model ranked them 49th and 63rd out of 68,673, the simple method around 11,500th, tied with 12,489 other species.

![Lift by list size](assets/fig3_c11_lift.png)

## What it learned on its own

![The model's surprise, base by base](assets/fig4_surprise.png)

- **Reading frames.** 94 % of its generated sequences have a frame with no stop codon. A 5th-order Markov chain manages 0.1 %.
- **The vertebrate mitochondrial code.** After a vertebrate primer, it writes 49 times fewer `AGA`/`AGG`, which are stop codons there and serine codons in insects. Nobody told it which lineage it was reading.
- **Where DNA may vary.** 78 % of its uncertainty on unseen species sits on the third base of codons, and 4 % on the second.
- **"I don't know".** It separates intact barcodes from frame-shifted ones with an AUROC of 0.997.

What it does **not** do better than the simple method is identify the genus. The 8-mer nearest neighbour reaches 97 % on known species and 83 % on unseen ones.

## Results

| # | Belief | Measured | Verdict |
|---|---|---|---|
| C1 | 40–70 % unique sequences | 61.7 % | confirmed |
| C2 | overfit sanity check in < 500 steps | 510 | refuted, narrowly |
| C3 | 0.8–1.4 bit/base on unseen species | 0.349 | refuted (far better) |
| C4 | ≥ 95 % generated genes without stop | 94.2 % | refuted, narrowly |
| C5 | vertebrate code ratio ≥ 5 | 49 | confirmed, narrowly |
| C6 | learning order: local before abstract | vertebrate code first | refuted |
| C7 | A's embeddings beat 8-mers on unseen | 59.8 vs 83.4 % | refuted |
| C8 | B ≥ 80 % on unseen | 51.6 % (undertrained) | refuted |
| C9 | detects artificial DNA | 1.000 / 0.99999975 / 0.997 | confirmed |
| C10 | swapped labels, AUROC ≥ 0.95 | 0.9497 | refuted |
| C11a | lift@500 ≥ 3 | 1.62 | refuted |
| C11b | ≥ +20 % over 8-mers | +50 %, 3 vs 2 | confirmed by the letter only, not significant |
| C12 | 30 M ≈ 50 M at equal compute | +3.2 % | refuted (50 M kept) |
| C13 | 100–125 k tokens/s | 115 k | confirmed |

![Three sizes at equal compute](assets/fig1_courbes.png)

## Installation

Python 3.10, an NVIDIA GPU with 24 GB (an RTX 3090 is enough), about 32 GB of RAM and 25 GB of disk.

```bash
git clone https://github.com/geekourson/linne.git && cd linne
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The scripts use the first visible GPU. Pick a card with `CUDA_VISIBLE_DEVICES=N`. Optionally, `LINNE_GPU=3090` makes them stop if the visible card has another name. The original runs used `CUDA_VISIBLE_DEVICES=1 LINNE_GPU=3090`, because the machine shares a second card with other services.

## Reproducing the experiment

Real order, real commands. Durations are those of the original run.

```bash
# 0. Taxonomies: the NCBI taxdump archives of 2018-12-01 and 2026-11-01
for d in 2018-12-01 2026-11-01; do
  mkdir -p data/taxo/taxdump_$d
  curl -sSo data/taxo/taxdump_$d/taxdmp_$d.zip \
    https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump_archive/taxdmp_$d.zip
  unzip -q -o data/taxo/taxdump_$d/taxdmp_$d.zip nodes.dmp names.dmp merged.dmp -d data/taxo/taxdump_$d
done

# 1. Data: 3,117,091 GenBank records, one request at a time (3 h 33)
python3 scripts/telecharger.py --sortie data/brut/lots
python3 preparer.py --lots data/brut/lots --sortie data/prep            # 9 min

# 2. Sanity check, then the main run (4 h 14)
python3 train.py --overfit --overfit-games 100 --overfit-steps 1200 --batch-size 16 \
  --data-dir data/prep --run-name overfit_c2
python3 train.py --run-name linne50m_r1 --data-dir data/prep --n-layer 16 --n-head 8 \
  --n-embd 512 --mlp-hidden 1408 --batch-size 48 --max-steps 34000 --warmup-steps 1000 \
  --snapshot-every 1000 --eval-interval 500 --eval-batches 40

# 3. Evaluations of model A (C3 to C7, C9)
python3 mesurer_pertes.py --ckpt checkpoints/linne50m_r1_best.pt --out logs/eval/c3_pertes.json
python3 evaluer_generation.py --ckpt checkpoints/linne50m_r1_best.pt --out logs/eval/gen_final.json
python3 markov.py --train data/prep/train.bin --n 2000 --out logs/eval/generees/markov5_brut.txt
python3 evaluer_generation.py --fichier logs/eval/generees/markov5_brut.txt --out logs/eval/gen_markov5.json
python3 evaluer_anomalies.py --ckpt checkpoints/linne50m_r1_best.pt --out logs/eval/c9.json
python3 evaluer_knn.py --ckpt checkpoints/linne50m_r1_best.pt --out logs/eval/c7_knn.json \
  --sauver-emb checkpoints/emb_refs_A.pt

# 4. Model B, original recipe (C8, C10)
python3 entrainer_b.py --ckpt-a checkpoints/linne50m_r1_best.pt --nom b_principal
python3 evaluer_b.py --ckpt-b checkpoints/b_principal.pt --out logs/eval/c8_c10.json

# 5. C11: five out-of-sample B_k models (final recipe D-013, ~3 h each), scores, freeze
for k in 0 1 2 3 4; do
  python3 entrainer_b.py --ckpt-a checkpoints/linne50m_r1_best.pt --nom b_pli$k --exclure-pli $k \
    --compiler --lot 48 --mult-lr-taxons 10 --geler 12 --plafond 5 --pas 48500 \
    --eval-chaque 4000 --masquer --prototypes 5
done
python3 c11_scores.py --plis-b checkpoints/b_pli{0,1,2,3,4}.pt \
  --ckpt-a checkpoints/linne50m_r1_best.pt --out logs/eval/c11_scores.tsv
sha256sum logs/eval/c11_scores.tsv          # compare with docs/c11/c11_scores.sha256

# 6. C12: 30 M and 75 M at equal compute
python3 train.py --run-name linne30m_iso --n-layer 10 --n-head 8 --n-embd 512 --mlp-hidden 1408 \
  --batch-size 48 --max-steps 55700 --warmup-steps 1000
python3 train.py --run-name linne75m_iso --n-layer 16 --n-head 10 --n-embd 640 --mlp-hidden 1728 \
  --batch-size 48 --max-steps 23100 --warmup-steps 1000

# 7. Last, once: the 2026 taxonomy
python3 c11_verdict.py --scores logs/eval/c11_scores.tsv --out logs/eval/c11_verdict.json
```

The C11 folds are fixed in [`data/prep/plis_c11.json`](data/prep/plis_c11.json) (seed 1234), and the vocabulary in [`data/prep/vocab.json`](data/prep/vocab.json). You can check the frozen scores without retraining anything; see [`docs/c11/`](docs/c11/).

## The files

| File | Role |
|---|---|
| `model.py`, `train.py` | the decoder (Llama-like) and its training loop, taken from [Philidor](https://github.com/geekourson/philidor) |
| `vocab.py` | one base = one token, 24 entries |
| `preparer.py` | 2018 lineage, PTGS filter, deduplication, per-species split, uint8 encoding |
| `modele_b.py`, `entrainer_b.py` | model B: A's trunk plus hierarchical order › family › genus heads |
| `outils.py`, `knn.py`, `markov.py` | KV-cached generation, 8-mer and embedding nearest neighbours, Markov baseline |
| `mesurer_pertes.py`, `evaluer_*.py` | evaluations C3 to C10 |
| `c11_scores.py`, `c11_verdict.py` | the retrospective test, in two separate steps |
| `scripts/telecharger.py` | GenBank download, one request at a time |
| `scripts/diag_b.py` | the diagnosis of model B's plateau (accuracy by genus frequency) |
| `scripts/c11_*.py`, `scripts/perte_par_position_codon.py` | exploratory analyses run after the verdicts |
| `scripts/figures_article.py` | the figures in `assets/`, from the logs |
| `scripts/convertir_hf.py`, `scripts/cartes_hf/` | conversion to the Hugging Face format, with numerical checks |
| `scripts/faisabilite/` | the feasibility study: genus changes between two taxdumps, COI before 2019 |
| `demo/serveur.py`, `scripts/preparer_demo.py` | the CPU inference service behind the online demo |
| `tests/test_outils.py` | KV-cache generation must match naive generation |
| `logs/eval/`, `logs/runs/` | evaluation results and training metrics |

## Traps encountered

| Trap | Symptom | Fix |
|---|---|---|
| `COX1[gene]` also matches the PTGS1 enzyme | a frog mRNA in the very first record | keep the definition line, filter |
| Taxa created after the cut-off | 2.1 % of pre-2018 sequences carry a future name | keep them unlabelled: no leak, no loss |
| Training budget sized on a 20 k sample | model B at 52 %, still climbing | budget in epochs, not in steps |
| 39,000-class softmax | 0 % on rare genera, **even on their own training data** | hierarchical softmax + prototypes: 57 → 90 % |
| Runs of `NNNN` in a young model | 98.7 % "valid genes" at step 1,000 | read the samples, not only the metric |
| Nearly binary baseline score | 12,489 species tied at the maximum | rank-based metrics need graded scores |
| Relative criterion on tiny counts | "+50 %" = 3 positives vs 2 | put the significance test in the belief |

## License

Code under MIT license, see [LICENSE](LICENSE).

Sequences come from [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) and taxonomies from the [NCBI Taxonomy](https://www.ncbi.nlm.nih.gov/taxonomy). Neither is redistributed here: the scripts download them.

## Author

Billy Girboux, [billygirboux.fr](https://www.billygirboux.fr) · [LinkedIn](https://www.linkedin.com/in/billy-girboux)

<br>

---

<a name="linne-fr"></a>

# Linné (Français)

[English](#linné) · **Français**

Un modèle de langage entraîné de zéro sur des **codes-barres ADN** (gène COI), qui **ne reçoit jamais la moindre règle de biologie**.

Il lit des lettres, A, C, G, T, une par une, et sa seule tâche est de deviner la suivante. Il ne sait pas ce qu'est un gène, un codon ou une protéine, ni qu'il existe des insectes et des vertébrés. On regarde ensuite ce qu'il en a déduit seul. Et on lui demande si, avec ce qu'on savait en 2018, il aurait pu signaler les espèces que les taxonomistes ont reclassées depuis.

```
0,35 bit/base   pour prédire l'ADN de 17 576 espèces jamais vues (j'avais prédit 3 fois plus)
94 %            de ses séquences générées librement sont des gènes lisibles (chaîne de Markov : 0,1 %)
0,997           d'AUROC pour détecter un ADN abîmé (plus proche voisin 8-mers : 0,767)
51 M            de paramètres, entraîné de zéro en 4 h 14 sur une seule RTX 3090 bridée à 280 W
5 / 13          croyances pré-enregistrées confirmées, 8 réfutées
```

**[Lire l'article complet et essayer la démo](https://www.billygirboux.fr/linne)** : le récit du projet, les 13 prédictions écrites avant la première donnée, et les erreurs. La démo audite vos propres séquences COI.

**Les modèles** : [linne-50m](https://huggingface.co/billygeekourson/linne-50m) (génératif, chargeable comme un Llama standard) et [linne-b-50m](https://huggingface.co/billygeekourson/linne-b-50m) (les cinq modèles B du test rétrospectif).

## La méthode : écrire ses croyances d'abord

Avant le téléchargement de la première séquence, j'ai commité [`CROYANCES.md`](CROYANCES.md) : **13 prédictions chiffrées et réfutables**, chacune avec son critère. C'était le 2026-11-24 à 15:32:55 UTC, et le fichier n'a plus jamais été modifié : il est reproduit ici tel quel.

Les verdicts, chacun selon son critère tel qu'il est écrit, sont dans [`CROYANCES-VERDICT.md`](CROYANCES-VERDICT.md). Les choix de conception sont dans [`DECISIONS.md`](DECISIONS.md), et les mesures brutes dans [`logs/eval/`](logs/eval/).

## Le test phare : 2018 contre 2026

| | positifs dans le top 500 | lift@500 | AUROC |
|---|---|---|---|
| modèle B | 3 | 1,62 | 0,624 |
| plus proche voisin 8-mers | 2 | 1,08 | 0,603 |
| hasard | 1,86 | 1 | 0,5 |

- Le signal est réel mais faible, et l'écart avec la méthode simple **n'est pas significatif** : l'intervalle de confiance bootstrap à 95 % va de −3 à +6 positifs.
- **Le cas frappant** : *Cuvierina pacifica* et *C. cancapae*, deux escargots marins (des ptéropodes) que la taxonomie NCBI de 2018 rangeait parmi les carabes (*Carabus*). Le modèle les classe 49ᵉ et 63ᵉ sur 68 673. La méthode simple les classe vers le 11 500ᵉ rang, à égalité avec 12 489 autres espèces.

Les commandes pour tout reproduire, le rôle de chaque fichier et les pièges rencontrés sont dans la partie anglaise ci-dessus. Les commentaires du code et les journaux du projet sont en français.

## Licence

Code sous licence MIT, voir [LICENSE](LICENSE). Les séquences viennent de [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) et les taxonomies de [NCBI Taxonomy](https://www.ncbi.nlm.nih.gov/taxonomy). Elles ne sont pas redistribuées ici : les scripts les téléchargent.

## Auteur

Billy Girboux, [billygirboux.fr](https://www.billygirboux.fr) · [LinkedIn](https://www.linkedin.com/in/billy-girboux)
