"""Exploratoire : quelles espèces reclassées depuis 2018 figurent dans le top 100 et le top 500 du modèle B ?"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import preparer as P
sys.argv = ["c11_verdict.py", "--scores", "logs/eval/c11_scores.tsv", "--out", "/dev/null"]
src = open("c11_verdict.py").read()
src = src.replace("y.append(pos); sB.append", "esp.append((s, g, d)); y.append(pos); sB.append")
src = src.replace("y, sB, s8, sA, stats = [], [], [], [], collections.Counter()", "esp = []; y, sB, s8, sA, stats = [], [], [], [], collections.Counter()")
src = src.replace("    json.dump(res, open(a.out, \"w\"), indent=1)\n    print(json.dumps(res, indent=1))",
                  "    return np.array(y), np.array(sB), np.array(s8), esp, n18, n26")
ns = {}; exec(compile(src.replace('if __name__ == "__main__":\n    main()', ''), "c11_verdict.py", "exec"), ns)
y, sB, s8, esp, n18, n26 = ns["main"]()
rB = np.argsort(np.argsort(-sB, kind="mergesort")); r8 = np.argsort(np.argsort(-np.nan_to_num(s8, nan=-1e9), kind="mergesort"))
for i in np.argsort(-sB, kind="mergesort")[:2000]:
    if y[i]:
        s, g, d = esp[i]
        print(f"rang B {rB[i]+1:>5} | rang 8-mers {r8[i]+1:>6} | {n18.get(s,'?')} : genre 2018 {n18.get(g,'?')} -> 2026 {n26.get(d,'?')}")
