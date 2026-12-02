"""C7 (et la baseline de C8) : identification au rang du genre par plus proche voisin.

Références : séquences d'entraînement étiquetées (genre 2018 connu).
Requêtes   : val_vues et val_inedites étiquetées.
Deux représentations :
  - 8-mers (baseline triviale) ;
  - embeddings moyennés du modèle A, qui n'a JAMAIS vu d'étiquette.
Le voisin est le top-1 au cosinus ; son genre est la prédiction.

    python3 evaluer_knn.py --ckpt checkpoints/linne50m_r1_best.pt --out logs/eval/c7_knn.json
"""
import argparse, json, os, time
import numpy as np
import torch

import outils as O
from knn import Index8, IndexDense


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--meta", default="data/prep/sequences.tsv.gz")
    ap.add_argument("--max-requetes", type=int, default=20000)
    ap.add_argument("--max-refs", type=int, default=0, help="0 = toutes")
    ap.add_argument("--sauver-emb", help="fichier .pt où garder les embeddings des références")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    dev = O.appareil()
    refs, req = [], {"val_vues": [], "val_inedites": []}
    for d in O.lire_meta(a.meta):
        if not d["genus"]:
            continue
        if d["split"] == "train":
            refs.append(d)
        else:
            req[d["split"]].append(d)
    rng = np.random.default_rng(1234)
    if a.max_refs and len(refs) > a.max_refs:
        refs = [refs[i] for i in rng.choice(len(refs), a.max_refs, replace=False)]
    for k in req:
        if len(req[k]) > a.max_requetes:
            req[k] = [req[k][i] for i in rng.choice(len(req[k]), a.max_requetes, replace=False)]
    g_ref = np.array([d["genus"] for d in refs])
    res = dict(n_refs=len(refs), n_requetes={k: len(v) for k, v in req.items()})
    print(f"[knn] {len(refs):,} références, requêtes {res['n_requetes']}", flush=True)

    idx8 = Index8([d["sequence"] for d in refs], dev)
    print(f"[knn] index 8-mers construit ({time.time()-t0:.0f} s)", flush=True)
    for k, ds in req.items():
        s, i = idx8.chercher([d["sequence"] for d in ds], k=1)
        g = np.array([d["genus"] for d in ds])
        res[f"kmer8_{k}_exactitude_genre"] = float((g_ref[i[:, 0].numpy()] == g).mean())
        res[f"kmer8_{k}_sim_mediane"] = float(s[:, 0].median())
    del idx8; torch.cuda.empty_cache()

    if a.ckpt:
        m, ck = O.charger(a.ckpt, dev)
        res["ckpt"] = a.ckpt; res["step"] = ck.get("step")
        uids = [d["uid"] for d in refs]
        if a.sauver_emb and os.path.exists(a.sauver_emb):
            sv = torch.load(a.sauver_emb)
            assert sv["uids"] == uids, "embeddings sauvegardés pour d'autres références"
            E = sv["E"].float()
            print(f"[knn] embeddings des références relus : {a.sauver_emb}", flush=True)
        else:
            E = O.embeddings(m, [d["sequence"] for d in refs], lot=96)
            print(f"[knn] embeddings des références ({time.time()-t0:.0f} s)", flush=True)
            if a.sauver_emb:
                torch.save(dict(E=E.half(), uids=uids, ckpt=a.ckpt), a.sauver_emb)
        idxA = IndexDense(E, dev)
        for k, ds in req.items():
            Q = O.embeddings(m, [d["sequence"] for d in ds], lot=96)
            s, i = idxA.chercher(Q, k=1)
            g = np.array([d["genus"] for d in ds])
            res[f"modeleA_{k}_exactitude_genre"] = float((g_ref[i[:, 0].numpy()] == g).mean())
    res["duree_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
