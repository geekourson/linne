"""C11, étape 2 (en dernier) : jointure des scores avec la taxonomie du 2026-11-01.

Positif = le taxid de genre a changé entre 2018-12-01 et 2026-11-01 (en suivant merged.dmp),
sauf renommage d'un genre entier (même taxid de genre) et déplacement en bloc (au moins 80 % des
espèces du genre 2018 partent vers le même nouveau genre). Les espèces disparues sont retirées.
Métriques : lift@500 et précision moyenne, pour le modèle B, la baseline et le score exploratoire.

    python3 c11_verdict.py --scores logs/eval/c11_scores.tsv --out logs/eval/c11_verdict.json
"""
import argparse, collections, json, math
import numpy as np

import preparer as P

TAXO_2026 = "data/taxo/taxdump_2026-11-01"


def genre_de(t, parent, rang):
    while t in parent and t != 1:
        if rang[t] == "genus":
            return t
        t = parent[t]
    return 0


def precision_moyenne(y, s):
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].mean()) if y.sum() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p18, r18, n18 = P.charger_taxo(P.TAXO_2018)
    p26, r26, n26 = P.charger_taxo(TAXO_2026)
    merged = {}
    for l in open(f"{TAXO_2026}/merged.dmp"):
        x = l.rstrip("\t|\n").split("\t|\t"); merged[int(x[0])] = int(x[1])
    lignes = [l.rstrip("\n").split("\t") for l in open(a.scores)][1:]
    # taille des genres 2018 (espèces binomiales de tout le taxdump) et destinations
    especes_genre18 = collections.defaultdict(list)
    import re
    binome = re.compile(r"^[A-Z][a-z]+ [a-z]+$")   # même règle que la faisabilité F-6
    for t, r in r18.items():
        if r == "species" and binome.match(n18.get(t, "")):
            especes_genre18[genre_de(t, p18, r18)].append(t)
    def destination(t):
        t2 = merged.get(t, t)
        return genre_de(t2, p26, r26) if t2 in p26 else None
    dest_genre = {}
    for g in {int(l[2]) for l in lignes}:
        ds = [destination(t) for t in especes_genre18[g]]
        ds = [d for d in ds if d]
        c = collections.Counter(ds)
        dest_genre[g] = (c.most_common(1)[0], len(ds)) if ds else ((None, 0), 0)
    y, sB, s8, sA, stats = [], [], [], [], collections.Counter()
    for l in lignes:
        s, g, elig = int(l[0]), int(l[2]), int(l[6])
        if not elig:
            stats["non_eligible"] += 1; continue
        d = destination(s)
        if d is None:
            stats["disparue"] += 1; continue
        if d == g:
            pos = 0
        else:
            (gmaj, nmaj), ntot = dest_genre[g]
            if gmaj == d and ntot and nmaj / ntot >= 0.8:
                stats["exclu_deplacement_en_bloc"] += 1; continue
            pos = 1
        stats["positifs" if pos else "negatifs"] += 1
        y.append(pos); sB.append(float(l[7])); s8.append(float(l[8])); sA.append(float(l[9]))
    y = np.array(y); taux = y.mean()
    res = dict(stats=dict(stats), n_evalue=len(y), taux_de_base=float(taux))
    for nom, sc in (("modeleB", sB), ("kmer8", s8), ("exploratoire_A", sA)):
        sc = np.nan_to_num(np.array(sc), nan=-1e9)
        o = np.argsort(-sc, kind="mergesort")[:a.top]
        res[nom] = dict(positifs_top=int(y[o].sum()), lift_top=float(y[o].mean() / taux),
                        precision_moyenne=precision_moyenne(y, sc))
    res["c11a_lift_modele_ge_3"] = res["modeleB"]["lift_top"] >= 3
    res["c11b_gain_relatif"] = res["modeleB"]["lift_top"] / res["kmer8"]["lift_top"] - 1
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
