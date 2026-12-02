"""C9 : le modèle A sait-il dire « ceci n'est pas un vrai code-barres » ?

Score = perte moyenne par base du modèle A (bits). Négatifs : séquences réelles de val_inedites.
Positifs : (1) aléatoires de même composition ; (2) mélangées par codon dans le cadre ouvert ;
(3) 5 % de positions avec un indel d'une base ; (exploratoire) un seul indel.
Baseline : 1 - cosinus au plus proche voisin d'entraînement (8-mers).

    python3 evaluer_anomalies.py --ckpt checkpoints/linne50m_r1_best.pt --out logs/eval/c9.json
"""
import argparse, json, os, random, time
import numpy as np

import outils as O
from knn import Index8


def aleatoire(s, rng):
    """Séquence de même longueur et de même composition en bases, tirée indépendamment."""
    return "".join(rng.choice(list("ACGT"), size=len(s), p=O.composition([s])))


def melange_codons(s, rng):
    c = O.cadres_ouverts(s, O.STOPS_INV)
    c = c[0] if c else 0
    cs = O.codons(s, c); rng.shuffle(cs)
    return s[:c] + "".join(cs)


def indels(s, rng, taux=None, n=None):
    s = list(s)
    if n is not None:
        pos = [int(rng.integers(30, len(s) - 30))]
    else:
        pos = [i for i in range(len(s)) if rng.random() < taux]
    for p in sorted(pos, reverse=True):
        if rng.random() < 0.5:
            del s[p]
        else:
            s.insert(p, "ACGT"[int(rng.integers(4))])
    return "".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--meta", default="data/prep/sequences.tsv.gz")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time(); dev = O.appareil()
    rng = np.random.default_rng(1234)
    reels = [d["sequence"] for d in O.requetes(a.meta, "val_inedites", a.n,
                                                filtre=lambda d: d["longueur"] >= 400 and
                                                set(d["sequence"]) <= set("ACGT"))]
    jeux = {"aleatoire": [aleatoire(s, rng) for s in reels],
            "melange_codons": [melange_codons(s, rng) for s in reels],
            "indels_5pc": [indels(s, rng, taux=0.05) for s in reels],
            "exploratoire_un_indel": [indels(s, rng, n=1) for s in reels]}
    m, ck = O.charger(a.ckpt, dev)
    refs = [d["sequence"] for d in O.lire_meta(a.meta, splits={"train"})]
    idx8 = Index8(refs, dev)
    pA_reel = np.array(O.perte_par_sequence(m, reels))
    s8, _ = idx8.chercher(reels, k=1); b_reel = 1 - s8[:, 0].numpy()
    res = dict(ckpt=a.ckpt, step=ck.get("step"), n=len(reels),
               perte_mediane_reels_bits=float(np.median(pA_reel)))
    for nom, js in jeux.items():
        pA = np.array(O.perte_par_sequence(m, js))
        s8, _ = idx8.chercher(js, k=1); b = 1 - s8[:, 0].numpy()
        res[nom] = dict(auroc_modeleA=O.auroc(pA, pA_reel), auroc_kmer8=O.auroc(b, b_reel),
                        perte_mediane_bits=float(np.median(pA)))
        print(nom, res[nom], flush=True)
    res["duree_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
