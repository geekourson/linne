"""Diagnostic D-012 bis : le plateau du modèle B vient-il de l'optimisation (sous-apprentissage)
ou de la généralisation ? On mesure l'exactitude au genre sur des séquences d'ENTRAÎNEMENT de B,
puis on regarde la norme des lignes de la tête « genre » selon la fréquence du genre à l'entraînement.

    python3 scripts/diag_b.py --ckpt-b checkpoints/b_pli0.pt --out logs/eval/diag_b_pli0.json
"""
import argparse, collections, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import outils as O
import entrainer_b as EB

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt-b", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=4000); a = ap.parse_args()
dev = O.appareil(); mb, cl, ck = O.charger_b(a.ckpt_b, dev)
r = ck["recette"]; meta = "data/prep/sequences.tsv.gz"
plis = EB.plis_c11(meta, "data/prep/plis_c11.json")
train, val = EB.charger_donnees(meta, ck["exclure_pli"], plis, plafond=r["plafond"])
freq = collections.Counter(d["genus"] for d in train if d["genus"])
rng = np.random.default_rng(1234)
ech = [train[i] for i in rng.choice(len(train), a.n, replace=False)]
ctx = torch.autocast("cuda", dtype=torch.bfloat16)
def exactitude(ds):
    ok = []; fr = []
    for sous, (ids, lon, et) in O.lots_b(ds, cl, dev):
        with ctx: p = mb.predire(ids, lon)
        for d, g, y in zip(sous, p["genus"].tolist(), et["genus"].tolist()):
            if y > 0: ok.append(g == y); fr.append(freq[d["genus"]])
    ok, fr = np.array(ok), np.array(fr)
    out = dict(n=int(len(ok)), exactitude=float(ok.mean()))
    for lo, hi in ((1, 2), (2, 5), (5, 20), (20, 100), (100, 10**9)):
        m = (fr >= lo) & (fr < hi)
        out[f"genres_vus_{lo}_{hi}"] = dict(n=int(m.sum()), exactitude=float(ok[m].mean()) if m.any() else None)
    return out
res = dict(ckpt_b=a.ckpt_b, recette=r, train=exactitude(ech), val_vues=exactitude(val))
W = mb.tetes["genus"].weight.detach().float().norm(dim=1).cpu().numpy()
inv = {v: k for k, v in cl["genus"].items()}
fr_cl = np.array([freq[inv[i]] if i in inv else 0 for i in range(len(W))])
res["norme_tete_genre"] = {f"{lo}_{hi}": float(np.median(W[(fr_cl >= lo) & (fr_cl < hi)]))
                           for lo, hi in ((1, 2), (2, 5), (5, 20), (20, 100), (100, 10**9))}
json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))
