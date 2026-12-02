"""Baseline triviale pour C4 à C6 : chaîne de Markov d'ordre 5 sur les bases (CROYANCES.md).

Alphabet réduit à 6 symboles : A C G T, « autre » (N et codes ambigus) et « frontière »
(<bos>/<eos>). Pour un ordre 5, on compte donc 6^6 = 46 656 cases. Entraînée sur le même
train.bin que le modèle ; on génère depuis une frontière jusqu'à la frontière suivante.

    python3 markov.py --train data/prep/train.bin --n 2000 --out logs/eval/generees/markov5.txt
"""
import argparse, os
import numpy as np

import vocab as V

ORDRE = 5
SYM = "ACGTN|"


def vers6(ids):
    t = np.full(256, 4, dtype=np.uint8)               # autre -> N
    for i, b in enumerate("ACGT"):
        t[V.STOI[b]] = i
    t[V.STOI["<bos>"]] = 5; t[V.STOI["<eos>"]] = 5; t[V.STOI["<pad>"]] = 5
    s = t[ids]
    # <eos><bos> donnerait deux frontières de suite, un contexte « || » qui n'existe qu'entre
    # séquences : on garde une seule frontière par séquence (on retire les <eos>).
    return s[ids != V.STOI["<eos>"]]


def ajuster(train, max_tokens):
    data = np.memmap(train, dtype=np.uint8, mode="r")
    n = min(len(data), max_tokens)
    s = vers6(np.asarray(data[:n])).astype(np.int64)
    n = len(s)
    idx = np.zeros(n - ORDRE, dtype=np.int64)
    for k in range(ORDRE + 1):
        idx = idx * 6 + s[k:n - ORDRE + k]
    comptes = np.bincount(idx, minlength=6 ** (ORDRE + 1)).reshape(6 ** ORDRE, 6).astype(np.float64)
    # Contextes de départ réels : les 5 symboles qui précèdent le premier symbole d'une séquence
    # (fin de la séquence précédente + frontière). Sans eux, la génération partirait d'un
    # contexte « ||||| » jamais observé et s'arrêterait au bout de quelques bases.
    debuts = np.nonzero(s[ORDRE:] == 5)[0] + ORDRE + 1
    debuts = debuts[debuts < n]
    departs = np.stack([s[d - ORDRE:d] for d in debuts[:100000]])
    return comptes + 0.01, departs  # lissage minime : aucune transition exactement impossible


def generer(comptes, departs, n, n_max, graine):
    rng = np.random.default_rng(graine)
    P = comptes / comptes.sum(1, keepdims=True)
    cum = P.cumsum(1)
    out = []
    for _ in range(n):
        ctx = [int(x) for x in departs[rng.integers(len(departs))]]
        s = []
        while len(s) < n_max:
            c = 0
            for x in ctx:
                c = c * 6 + x
            y = int(np.searchsorted(cum[c], rng.random()))
            y = min(y, 5)
            if y == 5:
                break
            s.append(SYM[y]); ctx = ctx[1:] + [y]
        out.append("".join(s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/prep/train.bin")
    ap.add_argument("--max-tokens", type=int, default=400_000_000)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--graine", type=int, default=1234)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C, departs = ajuster(a.train, a.max_tokens)
    seqs = generer(C, departs, a.n, 1000, a.graine)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(seqs) + "\n")
    L = [len(s) for s in seqs]
    print(f"{len(seqs)} séquences, longueur médiane {int(np.median(L))}, >= 500 : {np.mean(np.array(L) >= 500):.1%}")


if __name__ == "__main__":
    main()
