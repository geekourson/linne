"""C11, EXPLORATOIRE après le verdict (ne change aucun verdict) : baseline 8-mers SYMÉTRIQUE.

Constat du 2026-12-02 (démo D-014) : dans le protocole de C11, B_k n'a vu aucune espèce du pli k,
mais la baseline 8-mers n'excluait que l'espèce notée S elle-même. Une espèce sœur du même pli,
porteuse de la même erreur d'étiquette (cas Cuvierina pacifica / C. cancapae, toutes deux « Carabus »),
restait donc visible pour la baseline et pas pour B. Ce script refait le score de la baseline en
excluant, comme pour B_k, TOUTES les espèces du pli k. Mêmes séquences notées (même graine, même ordre).
Puis il applique exactement la jointure de c11_verdict.py et les métriques de c11_exploratoire.py.

    python3 scripts/c11_kmer_symetrique.py
"""
import collections, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

import outils as O
import preparer as P
from knn import Index8

BINOME = re.compile(r"^[A-Z][a-z]+ [a-z]+$")
MAX_SEQ = 20
META = "data/prep/sequences.tsv.gz"
SORTIE = "logs/eval/c11_scores_kmer_symetrique.tsv"


def scores():
    t0 = time.time(); dev = O.appareil()
    _, _, nom = P.charger_taxo(P.TAXO_2018)
    plis = {int(s): p for s, p in json.load(open("data/prep/plis_c11.json")).items()}
    tout = [d for d in O.lire_meta(META) if d["genus"]]
    par_esp = collections.defaultdict(list)
    for d in tout:
        if d["species"]:
            par_esp[d["species"]].append(d)
    rng = np.random.default_rng(1234)
    especes = sorted(s for s in par_esp if par_esp[s][0]["insecte"] and BINOME.match(nom.get(s, "")))
    sp_ref = np.array([d["species"] for d in tout]); g_ref = np.array([d["genus"] for d in tout])
    pli_ref = np.array([plis.get(int(s), -1) for s in sp_ref])
    idx8 = Index8([d["sequence"] for d in tout], dev)
    print(f"[sym] index 8-mers {len(tout):,} références ({time.time()-t0:.0f} s)", flush=True)
    anciens = {int(l.split("\t")[0]): l.rstrip("\n").split("\t") for l in open("logs/eval/c11_scores.tsv") if l[0].isdigit()}
    sortie = []
    for k in range(5):
        du_pli = [s for s in especes if plis.get(s) == k]
        notees, proprio = [], []
        for s in du_pli:      # même tirage que c11_scores.py (même graine, même ordre)
            ds = par_esp[s]
            if len(ds) > MAX_SEQ:
                ds = [ds[i] for i in sorted(rng.choice(len(ds), MAX_SEQ, replace=False))]
            notees += ds; proprio += [s] * len(ds)
        sim, vois = idx8.chercher([d["sequence"] for d in notees], k=200)
        sim, vois = sim.numpy(), vois.numpy()
        lignes_esp = collections.defaultdict(list)
        for i, s in enumerate(proprio):
            lignes_esp[s].append(i)
        manque = 0
        for s in du_pli:
            g = par_esp[s][0]["genus"]
            diff, sims = [], []
            for r in lignes_esp[s]:
                ok = (pli_ref[vois[r]] != k) & (sp_ref[vois[r]] != s)
                if ok.any():
                    j = int(np.argmax(ok))
                    diff.append(float(g_ref[vois[r][j]] != g)); sims.append(float(sim[r][j]))
                else:
                    manque += 1
            base = (np.mean(diff) + 1e-3 * (1 - np.mean(sims))) if diff else float("nan")
            l = list(anciens[s]); l[8] = repr(float(base))
            sortie.append(l)
        print(f"[sym] pli {k} : {len(du_pli):,} espèces, {manque} séquences sans voisin hors pli dans le top 200 "
              f"({time.time()-t0:.0f} s)", flush=True)
    with open(SORTIE, "w") as f:
        f.write(open("logs/eval/c11_scores.tsv").readline())
        for l in sortie:
            f.write("\t".join(l) + "\n")


def metriques():
    src = open("c11_verdict.py").read()
    src = src.replace("    json.dump(res, open(a.out, \"w\"), indent=1)\n    print(json.dumps(res, indent=1))",
                      "    return y, np.array(sB), np.array(s8), lignes")
    ns = {}
    exec(compile(src.replace('if __name__ == "__main__":\n    main()', ''), "c11_verdict.py", "exec"), ns)
    sys.argv = ["c11_verdict.py", "--scores", SORTIE, "--out", "/dev/null"]
    y, sB, s8, _ = ns["main"]()
    res = {}
    for nomsc, sc in (("modeleB", sB), ("kmer8_symetrique", s8)):
        sc = np.nan_to_num(sc, nan=-1e9)
        o = np.argsort(-sc, kind="mergesort")
        r = dict(auroc=float(O.auroc(sc[y == 1], sc[y == 0])))
        for kk in (100, 500, 1000, 2000, 5000, 10000):
            r[f"positifs_top{kk}"] = int(y[o[:kk]].sum()); r[f"lift_top{kk}"] = round(float(y[o[:kk]].mean() / y.mean()), 3)
        res[nomsc] = r
    rng = np.random.default_rng(1234); d = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y)); yy = y[i]
        t = [int(yy[np.argsort(-np.nan_to_num(sc[i], nan=-1e9), kind="mergesort")[:500]].sum()) for sc in (sB, s8)]
        d.append(t[0] - t[1])
    res["bootstrap_diff_positifs_top500_B_moins_kmer_sym"] = dict(
        moyenne=float(np.mean(d)), ic95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        part_sup_0=float(np.mean(np.array(d) > 0)))
    res["n"] = int(len(y)); res["positifs"] = int(y.sum())
    # rang des Cuvierina avec la baseline symétrique
    lignes = [l.rstrip("\n").split("\t") for l in open(SORTIE)][1:]
    sc = {int(l[0]): float(l[8]) for l in lignes if l[6] == "1"}
    vals = np.array(sorted((v for v in sc.values() if v == v), reverse=True))
    for s in (1632205, 1632204):
        res[f"rang_kmer_sym_{s}"] = int((vals > sc[s]).sum()) + 1 if sc[s] == sc[s] else None
        res[f"score_kmer_sym_{s}"] = sc[s]
    json.dump(res, open("logs/eval/c11_kmer_symetrique.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if not os.path.exists(SORTIE):
        scores()
    metriques()
