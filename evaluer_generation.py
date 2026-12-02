"""C4, C5, C6 : ce que le modèle A a appris de la biologie sans qu'on la lui donne.

    # un checkpoint (le modèle génère lui-même)
    python3 evaluer_generation.py --ckpt checkpoints/linne50m_r1_best.pt --out logs/eval/gen_final.json
    # des séquences déjà générées par une autre source (baseline de Markov)
    python3 evaluer_generation.py --fichier logs/eval/markov5_generees.txt --out logs/eval/gen_markov5.json

Mesures (définitions dans CROYANCES.md, précisées dans JOURNAL.md avant la première mesure) :
  C4  part des séquences générées (>= 500 bases) ayant au moins un cadre de lecture sans stop.
      Le jeu de stops dépend de la lignée : TAA/TAG (invertébré), plus AGA/AGG si la séquence
      est identifiée comme vertébrée par le plus proche voisin de 6-mers parmi des séquences réelles.
  C5  fréquence d'AGA+AGG dans le cadre de lecture réel de l'amorce, sur les bases 150 à 450,
      pour des amorces d'insecte contre des amorces de vertébré ; rapport insecte / vertébré.
  C6  KL de composition, périodicité 3 relative au réel, et les deux mesures précédentes.
"""
import argparse, json, os, random, sys, time
import numpy as np

import outils as O

BASES4 = O.BASES4


def profil6(seqs):
    idx = {a + b + c + d + e + f: i for i, (a, b, c, d, e, f) in enumerate(
        (a, b, c, d, e, f) for a in BASES4 for b in BASES4 for c in BASES4
        for d in BASES4 for e in BASES4 for f in BASES4)}
    M = np.zeros((len(seqs), 4096), dtype=np.float32)
    for r, s in enumerate(seqs):
        for i in range(len(s) - 5):
            j = idx.get(s[i:i + 6])
            if j is not None:
                M[r, j] += 1
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    return M


def references(meta, n, graine):
    """Séquences réelles de validation (jamais vues à l'entraînement), étiquetées 2018."""
    rng = random.Random(graine)
    tout = [d for d in O.lire_meta(meta, splits={"val_vues", "val_inedites"})
            if d["longueur"] >= 500 and d["phylum"]]
    rng.shuffle(tout)
    return tout[:n]


def taux_c4(seqs, vert_flags):
    ok = 0
    for s, v in zip(seqs, vert_flags):
        if O.cadres_ouverts(s, O.STOPS_VERT if v else O.STOPS_INV):
            ok += 1
    return ok / max(len(seqs), 1)


def mesurer(generees, refs, P_ref):
    longues = [s for s in generees if len(s) >= 500]
    res = dict(n_generees=len(generees), n_longues=len(longues),
               part_longues=len(longues) / max(len(generees), 1),
               longueur_mediane=float(np.median([len(s) for s in generees])) if generees else 0)
    if longues:
        P = profil6(longues)
        nn = (P @ P_ref.T).argmax(1)
        vert = [refs[j]["vertebre"] for j in nn]
        res["c4_taux_cadre_ouvert"] = taux_c4(longues, vert)
        res["c4_taux_cadre_ouvert_code_invertebre_seul"] = taux_c4(longues, [0] * len(longues))
        res["part_identifiees_vertebre"] = float(np.mean(vert))
        res["c6_kl_composition"] = O.kl(O.composition(longues), O.composition([d["sequence"] for d in refs]))
        res["c6_periodicite3"] = O.periodicite3(longues)
    return res


def c5(m, refs, n_par_groupe, graine):
    """Amorces de 150 bases réelles ; génération de 300 bases ; AGA+AGG dans le cadre réel de l'amorce."""
    groupes = {"insecte": [d for d in refs if d["insecte"] and len(d["sequence"]) >= 450],
               "vertebre": [d for d in refs if d["vertebre"] and len(d["sequence"]) >= 450]}
    out = {}
    for nom, ds in groupes.items():
        ds = ds[:n_par_groupe]
        cadres, reel_c, reel_n, gen_c, gen_n = [], 0, 0, 0, 0
        amorces, garde = [], []
        for d in ds:
            s = d["sequence"]
            ouverts = O.cadres_ouverts(s, O.STOPS_VERT if d["vertebre"] else O.STOPS_INV)
            if len(ouverts) != 1:   # cadre réel ambigu ou absent : on écarte
                continue
            garde.append((s, ouverts[0])); amorces.append(O.encoder(s[:150]))
        if m is not None and amorces:
            gen = O.generer(m, amorces, 300, temperature=1.0, graine=graine)
        else:
            gen = [None] * len(garde)
        for (s, c), g in zip(garde, gen):
            r = s[:450]
            fr = O.freq_aga(r, c, debut=150)
            ncod = len([x for x in O.codons(r, c)[(150 - c + 2) // 3:] if set(x) <= set(BASES4)])
            reel_c += fr * ncod; reel_n += ncod
            if g is not None and len(g) >= 300:
                gg = g[:450]
                fg = O.freq_aga(gg, c, debut=150)
                ng = len([x for x in O.codons(gg, c)[(150 - c + 2) // 3:] if set(x) <= set(BASES4)])
                if ng:
                    gen_c += fg * ng; gen_n += ng
        out[nom] = dict(n=len(garde), reel=(reel_c + 0.5) / (reel_n + 1),
                        genere=(gen_c + 0.5) / (gen_n + 1) if gen_n else None)
    rr = out["insecte"]["reel"] / out["vertebre"]["reel"]
    res = dict(groupes=out, rapport_reel=rr)
    if out["insecte"]["genere"] and out["vertebre"]["genere"]:
        rg = out["insecte"]["genere"] / out["vertebre"]["genere"]
        res.update(rapport_genere=rg, reproduction_log=float(np.log(rg) / np.log(rr)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--fichier", help="séquences déjà générées, une par ligne")
    ap.add_argument("--meta", default="data/prep/sequences.tsv.gz")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-ref", type=int, default=5000)
    ap.add_argument("--n-c5", type=int, default=600)
    ap.add_argument("--graine", type=int, default=1234)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    refs = references(a.meta, a.n_ref, a.graine)
    P_ref = profil6([d["sequence"] for d in refs])
    reel = mesurer([d["sequence"] for d in refs[:a.n]], refs, P_ref)
    m = None
    if a.ckpt:
        m, ck = O.charger(a.ckpt, O.appareil())
        generees = O.generer(m, [[O.encoder("")[0]]] * a.n, 1000, temperature=1.0, graine=a.graine)
        source = dict(ckpt=a.ckpt, step=ck.get("step"), tokens_vus=ck.get("tokens_seen"))
    else:
        generees = [l.strip() for l in open(a.fichier) if l.strip()][:a.n]
        source = dict(fichier=a.fichier)
    gen = mesurer(generees, refs, P_ref)
    if "c6_periodicite3" in gen:
        gen["c6_periodicite3_relative"] = gen["c6_periodicite3"] / reel["c6_periodicite3"]
    res = dict(source=source, reel=reel, genere=gen, temperature=1.0, graine=a.graine)
    if m is not None:
        res["c5"] = c5(m, refs, a.n_c5, a.graine)
    res["duree_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    os.makedirs(os.path.join(os.path.dirname(a.out) or ".", "generees"), exist_ok=True)
    nom = os.path.splitext(os.path.basename(a.out))[0]
    with open(os.path.join(os.path.dirname(a.out) or ".", "generees", nom + ".txt"), "w") as f:
        f.write("\n".join(generees) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
