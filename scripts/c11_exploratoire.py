"""C11, analyses EXPLORATOIRES après le verdict (ne comptent pas) : AUROC, lift à plusieurs seuils,
intervalle bootstrap de la différence de positifs dans le top 500 entre B et les 8-mers.
Réutilise exactement la jointure de c11_verdict.py (même étiquetage)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import c11_verdict as V
import outils as O

sys.argv = ["c11_verdict.py", "--scores", "logs/eval/c11_scores.tsv", "--out", "/dev/null"]
# on recopie la boucle de c11_verdict pour récupérer y, sB, s8, sA
src = open("c11_verdict.py").read()
src = src.replace("    json.dump(res, open(a.out, \"w\"), indent=1)\n    print(json.dumps(res, indent=1))",
                  "    return y, np.array(sB), np.array(s8), np.array(sA)")
ns = {}; exec(compile(src.replace('if __name__ == "__main__":\n    main()', ''), "c11_verdict.py", "exec"), ns)
y, sB, s8, sA = ns["main"]()
res = {}
for nom, sc in (("modeleB", sB), ("kmer8", s8), ("exploratoire_A", sA)):
    sc = np.nan_to_num(sc, nan=-1e9)
    o = np.argsort(-sc, kind="mergesort")
    r = dict(auroc=float(O.auroc(sc[y == 1], sc[y == 0])))
    for k in (100, 500, 1000, 2000, 5000, 10000):
        r[f"positifs_top{k}"] = int(y[o[:k]].sum()); r[f"lift_top{k}"] = float(y[o[:k]].mean() / y.mean())
    res[nom] = r
rng = np.random.default_rng(1234); d = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y)); yy = y[i]
    t = [int(yy[np.argsort(-np.nan_to_num(sc[i], nan=-1e9), kind="mergesort")[:500]].sum()) for sc in (sB, s8)]
    d.append(t[0] - t[1])
res["bootstrap_diff_positifs_top500_B_moins_kmer"] = dict(moyenne=float(np.mean(d)), ic95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                                          part_sup_0=float(np.mean(np.array(d) > 0)))
res["n"] = int(len(y)); res["positifs"] = int(y.sum())
json.dump(res, open("logs/eval/c11_exploratoire.json", "w"), indent=1); print(json.dumps(res, indent=1))
