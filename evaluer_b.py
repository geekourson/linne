"""C8 (identification par le modèle B contre les 8-mers) et C10 (étiquettes échangées).

    python3 evaluer_b.py --ckpt-b checkpoints/b_principal.pt --out logs/eval/c8_c10.json
Précisions de protocole : JOURNAL.md, entrée 2026-11-24T16:10Z.
"""
import argparse, collections, json, os, time
import numpy as np
import torch

import outils as O
from knn import Index8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-b", required=True)
    ap.add_argument("--meta", default="data/prep/sequences.tsv.gz")
    ap.add_argument("--max-requetes", type=int, default=20000)
    ap.add_argument("--frac-echange", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time(); dev = O.appareil()
    mb, cl, ck = O.charger_b(a.ckpt_b, dev)
    inv_genre = {v: k for k, v in cl["genus"].items()}
    refs = [d for d in O.lire_meta(a.meta, splits={"train"}) if d["genus"]]
    g_ref = np.array([d["genus"] for d in refs])
    idx8 = Index8([d["sequence"] for d in refs], dev)
    print(f"[C8] index 8-mers sur {len(refs):,} références ({time.time()-t0:.0f} s)", flush=True)
    res = dict(ckpt_b=a.ckpt_b)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16)

    # ---- C8 ----
    for split in ("val_vues", "val_inedites"):
        ds = O.requetes(a.meta, split, a.max_requetes)
        _, i8 = idx8.chercher([d["sequence"] for d in ds], k=1)
        g = np.array([d["genus"] for d in ds])
        pred = []
        for sous, (ids, lon, et) in O.lots_b(ds, cl, dev):
            with ctx:
                p = mb.predire(ids, lon)
            pred += [inv_genre.get(int(x), 0) for x in p["genus"].tolist()]
        pred = np.array(pred)
        connu = np.array([d["genus"] in cl["genus"] for d in ds])
        res[f"c8_{split}"] = dict(n=len(ds), part_genre_connu_de_B=float(connu.mean()),
                                   modeleB=float((pred == g).mean()),
                                   kmer8=float((g_ref[i8[:, 0].numpy()] == g).mean()))
        print(f"[C8] {split} : {res[f'c8_{split}']}", flush=True)

    # ---- C10 ----
    rng = np.random.default_rng(1234)
    ds = O.requetes(a.meta, "val_vues", a.max_requetes)
    genres_par_famille = collections.defaultdict(set)
    for d in refs:
        if d["family"] and d["genus"] in cl["genus"]:
            genres_par_famille[d["family"]].add(d["genus"])
    echange = np.zeros(len(ds), dtype=bool)
    annonce = [dict(d) for d in ds]
    candidats = [j for j, d in enumerate(ds) if len(genres_par_famille.get(d["family"], ())) >= 2]
    choisis = rng.choice(candidats, int(len(ds) * a.frac_echange), replace=False)
    for j in choisis:
        autres = sorted(genres_par_famille[ds[j]["family"]] - {ds[j]["genus"]})
        annonce[j]["genus"] = int(rng.choice(autres)); echange[j] = True
    scoreB = []
    for sous, (ids, lon, et) in O.lots_b(annonce, cl, dev):
        with ctx:
            _, det = mb.log_proba_chaine(ids, lon, et)
        scoreB += (-det["genus"]).tolist()
    scoreB = np.array(scoreB)
    _, i10 = idx8.chercher([d["sequence"] for d in ds], k=10)
    gA = np.array([d["genus"] for d in annonce])
    voisins = g_ref[i10.numpy()]
    base_bin = (voisins[:, 0] != gA).astype(float)
    base_grad = (voisins != gA[:, None]).mean(1)
    res["c10"] = dict(n=len(ds), n_echanges=int(echange.sum()),
                      auroc_modeleB=O.auroc(scoreB[echange], scoreB[~echange]),
                      auroc_kmer8_top1=O.auroc(base_bin[echange], base_bin[~echange]),
                      auroc_kmer8_top10_complementaire=O.auroc(base_grad[echange], base_grad[~echange]))
    print(f"[C10] {res['c10']}", flush=True)
    res["duree_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
