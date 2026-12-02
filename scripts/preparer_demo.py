"""D-014 : prépare les ressources du service de démonstration (demo/serveur.py).

Tout est calculé une fois ici, pour que le service démarre vite et n'écrive jamais rien.

  - noms.json        : nom 2018 de chaque classe de B (ordre, famille, genre), et pour chaque genre
                       connu de B sa famille et son ordre (pour l'audit d'une étiquette annoncée)
  - calibration.json : distribution de la perte de A (bit/base) sur de vrais COI inédits, et sur les
                       mêmes séquences abîmées (5 % d'indels) ; distribution du score de suspicion de B
                       sur les espèces d'insectes de C11 (fichier gelé docs/c11/c11_scores_2018.tsv.gz)
  - index8.npz       : index 8-mers réduit (une séquence par espèce), privé des espèces du pli 1,
                       exactement comme B_1 : les deux méthodes de la démo ont vu les mêmes espèces
  - exemples.json    : quelques séquences prêtes à coller

Le modèle de la démo est b_pli1 : il n'a jamais vu les espèces du pli 1, dont Cuvierina pacifica et
C. cancapae (le cas phare de C11). Ce choix est annoncé tel quel sur la page.

    python3 scripts/preparer_demo.py --sortie demo/ressources
"""
import argparse, collections, gzip, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

import outils as O
import preparer as P
from knn import csr
from evaluer_anomalies import indels, aleatoire

PLI = 1
GENRES_PARLANTS = ["Apis", "Bombus", "Vespa", "Papilio", "Pieris", "Coccinella", "Drosophila", "Aedes",
                   "Anopheles", "Musca", "Formica", "Lasius", "Vanessa", "Carabus", "Culex"]


def quantiles(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    q = np.linspace(0, 1, 201)
    return [float(v) for v in np.quantile(x, q)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/prep/sequences.tsv.gz")
    ap.add_argument("--ckpt-a", default="checkpoints/linne50m_r1_best.pt")
    ap.add_argument("--ckpt-b", default=f"checkpoints/b_pli{PLI}.pt")
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--n-calib", type=int, default=3000)
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.sortie, exist_ok=True)
    rng = np.random.default_rng(2026)
    parent, rang, nom = P.charger_taxo(P.TAXO_2018)
    plis = {int(s): p for s, p in json.load(open(os.path.join(os.path.dirname(a.meta), "plis_c11.json"))).items()}

    # 1) noms des classes de B, et parents des genres
    ck = torch.load(a.ckpt_b, map_location="cpu", weights_only=False)
    assert ck["exclure_pli"] == PLI
    cl = {r: {int(k): v for k, v in ck["classes"][r].items()} for r in ("order", "family", "genus")}
    cache = {}
    noms = {r: {str(i): nom.get(t, str(t)) for t, i in cl[r].items()} for r in cl}
    genres = {}
    for t, i in cl["genus"].items():
        lg = P.lignee(t, parent, rang, cache)
        genres[nom.get(t, str(t))] = dict(g=i, f=cl["family"].get(lg["family"], 0), o=cl["order"].get(lg["order"], 0),
                                         famille=nom.get(lg["family"], ""), ordre=nom.get(lg["order"], ""),
                                         classe=nom.get(lg["class"], ""), phylum=nom.get(lg["phylum"], ""))
    json.dump(dict(classes=noms, genres=genres), open(os.path.join(a.sortie, "noms.json"), "w"))
    print(f"[demo] noms : {len(genres):,} genres ({time.time()-t0:.0f} s)", flush=True)

    # 2) lecture des séquences
    tout = list(O.lire_meta(a.meta))
    par_esp = collections.defaultdict(list)
    for d in tout:
        if d["species"]:
            par_esp[int(d["species"])].append(d)
    print(f"[demo] {len(tout):,} séquences, {len(par_esp):,} espèces ({time.time()-t0:.0f} s)", flush=True)

    # 3) index 8-mers réduit : une séquence par espèce (la plus longue), espèces du pli 1 exclues
    refs = []
    for s, ds in par_esp.items():
        if plis.get(s) == PLI:
            continue
        ds = [d for d in ds if d["split"] == "train"]
        if not ds:
            continue
        d = max(ds, key=lambda d: (len(d["sequence"]), d["uid"]))
        refs.append((s, int(d["genus"] or 0), d["sequence"]))
    ip, c, v = csr([r[2] for r in refs])
    assert c.max() < 65536
    np.savez(os.path.join(a.sortie, "index8.npz"), indptr=ip, cols=c.astype(np.uint16), vals=v.astype(np.float16),
             espece=np.array([r[0] for r in refs], dtype=np.int64), genre=np.array([r[1] for r in refs], dtype=np.int64))
    json.dump({str(r[0]): nom.get(r[0], "") for r in refs} | {str(r[1]): nom.get(r[1], "") for r in refs if r[1]},
              open(os.path.join(a.sortie, "noms_index8.json"), "w"))
    print(f"[demo] index 8-mers : {len(refs):,} espèces, {len(c):,} k-mers ({time.time()-t0:.0f} s)", flush=True)

    # 4) calibration de A : vrais COI inédits contre les mêmes abîmés
    vi = [d["sequence"] for d in tout if d["split"] == "val_inedites"]
    vi = [vi[i] for i in rng.choice(len(vi), a.n_calib, replace=False)]
    mA, _ = O.charger(a.ckpt_a, O.appareil())
    reel = O.perte_par_sequence(mA, vi)
    abime = O.perte_par_sequence(mA, [indels(s, rng, taux=0.05) for s in vi])
    alea = O.perte_par_sequence(mA, [aleatoire(s, rng) for s in vi[:500]])
    sc = [l.rstrip("\n").split("\t") for l in gzip.open("docs/c11/c11_scores_2018.tsv.gz", "rt")][1:]
    sb = [float(l[7]) for l in sc if l[6] == "1" and l[7] != "nan"]
    calib = dict(perte_a_reel=quantiles(reel), perte_a_indels=quantiles(abime), perte_a_aleatoire=quantiles(alea),
                 score_b_c11=quantiles(sb), n=dict(reel=len(reel), indels=len(abime), aleatoire=len(alea), c11=len(sb)))
    json.dump(calib, open(os.path.join(a.sortie, "calibration.json"), "w"))
    for k in ("perte_a_reel", "perte_a_indels", "perte_a_aleatoire", "score_b_c11"):
        q = calib[k]
        print(f"[demo] {k:18s} médiane {q[100]:.3f}  q90 {q[180]:.3f}  q99 {q[198]:.3f}", flush=True)

    # 5) exemples : un insecte jamais vu de B_1, les Cuvierina, un vertébré, et deux ADN abîmés
    ex = []
    for g in GENRES_PARLANTS:
        cand = [s for s, ds in par_esp.items() if plis.get(s) == PLI and nom.get(int(ds[0]["genus"] or 0)) == g
                and 600 <= len(ds[0]["sequence"]) <= 700 and set(ds[0]["sequence"]) <= set("ACGT")]
        if cand:
            s = sorted(cand)[0]; d = par_esp[s][0]
            ex.append(dict(id="insecte", titre=f"{nom[s]} (insecte jamais vu par le modèle)", sequence=d["sequence"],
                           genre_annonce=g, accession=d["accession"]))
            break
    for s in (1632205, 1632204):
        d = max(par_esp[s], key=lambda d: len(d["sequence"]))
        ex.append(dict(id=f"cuvierina_{s}", titre=f"{nom[s]}, rangée dans Carabus en 2018 (mollusque en réalité)",
                       sequence=d["sequence"], genre_annonce="Carabus", accession=d["accession"]))
    vert = [d for d in tout if d["split"] == "val_inedites" and d["vertebre"] == 1 and 600 <= len(d["sequence"]) <= 700
            and set(d["sequence"]) <= set("ACGT")]
    d = vert[int(rng.integers(len(vert)))]
    ex.append(dict(id="vertebre", titre=f"{nom.get(int(d['species'] or 0), '?')} (vertébré, espèce inédite)",
                   sequence=d["sequence"], genre_annonce=nom.get(int(d["genus"] or 0), ""), accession=d["accession"]))
    s0 = ex[0]["sequence"]
    ex.append(dict(id="indels", titre="Le premier insecte, abîmé (5 % d'insertions et délétions)",
                   sequence=indels(s0, rng, taux=0.05), genre_annonce=ex[0]["genre_annonce"], accession=""))
    ex.append(dict(id="aleatoire", titre="ADN aléatoire de même composition", sequence=aleatoire(s0, rng),
                   genre_annonce="", accession=""))
    json.dump(ex, open(os.path.join(a.sortie, "exemples.json"), "w"), ensure_ascii=False, indent=1)
    for e in ex:
        print(f"[demo] exemple {e['id']}: {e['titre']} ({len(e['sequence'])} pb, {e['accession']})", flush=True)
    print(f"[demo] terminé ({time.time()-t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
