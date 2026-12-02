"""C11, étape 1 : scores de suspicion des espèces d'insectes, HORS ÉCHANTILLON, sans regarder 2026.

Pour chaque pli k : B_k (entraîné sans les espèces du pli k) note les espèces du pli k.
Baseline : plus proche voisin 8-mers, hors séquences de l'espèce notée.
Exploratoire : plus proche voisin dans l'espace des embeddings du modèle A, hors espèce.
Les définitions sont dans CROYANCES.md et JOURNAL.md (2026-11-24T16:10Z).
La taxonomie 2026 n'est PAS lue ici : c'est le rôle de c11_verdict.py, lancé après.

    python3 c11_scores.py --plis-b checkpoints/b_pli{0..4}.pt --ckpt-a ... --out logs/eval/c11_scores.tsv
"""
import argparse, collections, json, os, re, time
import numpy as np
import torch

import outils as O
import preparer as P
from knn import Index8, IndexDense

BINOME = re.compile(r"^[A-Z][a-z]+ [a-z]+$")
MAX_SEQ = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plis-b", nargs=5, required=True)
    ap.add_argument("--ckpt-a")
    ap.add_argument("--meta", default="data/prep/sequences.tsv.gz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time(); dev = O.appareil()
    _, _, nom = P.charger_taxo(P.TAXO_2018)
    plis = {int(s): p for s, p in json.load(open(os.path.join(os.path.dirname(a.meta), "plis_c11.json"))).items()}
    tout = [d for d in O.lire_meta(a.meta) if d["genus"]]
    par_esp = collections.defaultdict(list)
    for d in tout:
        if d["species"]:
            par_esp[d["species"]].append(d)
    rng = np.random.default_rng(1234)
    especes = sorted(s for s in par_esp if par_esp[s][0]["insecte"] and BINOME.match(nom.get(s, "")))
    print(f"[C11] {len(especes):,} espèces d'insectes binomiales avec séquences", flush=True)

    # index 8-mers sur toutes les séquences étiquetées (on exclura l'espèce notée)
    refs = tout
    sp_ref = np.array([d["species"] for d in refs]); g_ref = np.array([d["genus"] for d in refs])
    idx8 = Index8([d["sequence"] for d in refs], dev)
    print(f"[C11] index 8-mers ({time.time()-t0:.0f} s)", flush=True)
    idxA = None
    if a.ckpt_a:
        mA, _ = O.charger(a.ckpt_a, dev)
        idxA = IndexDense(O.embeddings(mA, [d["sequence"] for d in refs], lot=96), dev)
        print(f"[C11] embeddings A ({time.time()-t0:.0f} s)", flush=True)

    lignes = []
    ctx = torch.autocast("cuda", dtype=torch.bfloat16)
    for k, chemin in enumerate(a.plis_b):
        mb, cl, ck = O.charger_b(chemin, dev)
        assert ck["exclure_pli"] == k, f"{chemin} n'exclut pas le pli {k}"
        # genres connus de B_k avec au moins une autre espèce : on recompte depuis les classes de B_k
        esp_par_genre_k = collections.defaultdict(set)
        for d in tout:
            if d["split"] == "train" and d["species"] and plis.get(d["species"]) != k:
                esp_par_genre_k[d["genus"]].add(d["species"])
        du_pli = [s for s in especes if plis.get(s) == k]
        # 1) toutes les séquences notées du pli, en une seule liste (requêtes groupées : l'index
        #    entier passe sur le GPU une fois par lot de 2048 requêtes, pas une fois par espèce)
        notees, proprio = [], []
        for s in du_pli:
            ds = par_esp[s]
            if len(ds) > MAX_SEQ:
                ds = [ds[i] for i in sorted(rng.choice(len(ds), MAX_SEQ, replace=False))]
            notees += ds; proprio += [s] * len(ds)
        proprio = np.array(proprio)
        lp = []
        for sous, (ids, lon, et) in O.lots_b(notees, cl, dev):
            with ctx:
                tot, _ = mb.log_proba_chaine(ids, lon, et)
            lp += tot.tolist()
        lp = np.array(lp)
        sim, vois = idx8.chercher([d["sequence"] for d in notees], k=40)
        sim, vois = sim.numpy(), vois.numpy()
        if idxA is not None:
            QA = O.embeddings(mA, [d["sequence"] for d in notees], lot=96)
            _, vA = idxA.chercher(QA, k=40); vA = vA.numpy()
        # 2) agrégation par espèce
        debut_esp = {}
        for i, s in enumerate(proprio):
            debut_esp.setdefault(s, []).append(i)
        for s in du_pli:
            rows = debut_esp.get(s, [])
            g = par_esp[s][0]["genus"]
            eligible = g in cl["genus"] and len(esp_par_genre_k[g] - {s}) >= 1
            diff, sims, dA = [], [], []
            for r in rows:
                ok = sp_ref[vois[r]] != s
                if ok.any():
                    j = int(np.argmax(ok))
                    diff.append(float(g_ref[vois[r][j]] != g)); sims.append(float(sim[r][j]))
                if idxA is not None:
                    okA = sp_ref[vA[r]] != s
                    if okA.any():
                        dA.append(float(g_ref[vA[r][int(np.argmax(okA))]] != g))
            base = (np.mean(diff) + 1e-3 * (1 - np.mean(sims))) if diff else float("nan")
            expl = float(np.mean(dA)) if dA else float("nan")
            lignes.append((s, k, g, par_esp[s][0]["family"], len(par_esp[s]), len(rows), int(eligible),
                           float(-lp[rows].mean()), base, expl))
        print(f"[C11] pli {k} : {len(du_pli):,} espèces notées ({time.time()-t0:.0f} s)", flush=True)
        del mb; torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write("species\tpli\tgenus_2018\tfamily_2018\tn_seq_total\tn_seq_notees\teligible\t"
                "score_modeleB\tscore_kmer8\tscore_exploratoire_A\n")
        for l in lignes:
            f.write("\t".join(str(x) for x in l) + "\n")
    print(f"[C11] {len(lignes):,} lignes -> {a.out} ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
