"""Du téléchargement brut au corpus d'entraînement.

Étapes, dans l'ordre (les définitions sont figées dans CROYANCES.md) :
  1. filtre : RefSeq (accession avec « _ ») et PTGS (alias « COX1 » du gène
     nucléaire de la cyclooxygénase) exclus ; taxid absent du taxdump 2018 : séquence
     gardée SANS étiquette (taxid 0), donc pour le modèle A seulement ;
  2. lignée 2018 de chaque enregistrement (taxdump du 2018-12-01 UNIQUEMENT) ;
  3. fusion des séquences strictement identiques ;
  4. découpage par espèce : val_inedites = 5 % des espèces (genre ayant au moins 2 espèces),
     avec toutes leurs séquences ; val_vues = 2 % des séquences uniques restantes ;
  5. encodage en uint8, séquences concaténées et séparées par <eos><bos> (comme Philidor).

    python3 preparer.py --lots data/brut/lots --sortie data/prep
"""
import argparse, collections, glob, gzip, json, os, random, re, sys, time
import numpy as np
import vocab as V

RANGS = ["phylum", "class", "order", "family", "genus", "species"]
TAXO_2018 = "data/taxo/taxdump_2018-12-01"
INSECTA, VERTEBRATA = 50557, 7742
PTGS = re.compile(r"prostaglandin|ptgs|cyclooxygenase", re.I)


def charger_taxo(d):
    parent, rang = {}, {}
    with open(f"{d}/nodes.dmp") as f:
        for l in f:
            p = l.split("\t|\t", 3)
            t = int(p[0]); parent[t] = int(p[1]); rang[t] = p[2]
    nom = {}
    with open(f"{d}/names.dmp") as f:
        for l in f:
            p = l.rstrip("\t|\n").split("\t|\t")
            if p[3] == "scientific name":
                nom[int(p[0])] = p[1]
    return parent, rang, nom


def lignee(t, parent, rang, cache):
    if t in cache:
        return cache[t]
    out = {r: 0 for r in RANGS}; out["insecte"] = 0; out["vertebre"] = 0
    u = t
    while u in parent and u != 1:
        r = rang[u]
        if r in out and out[r] == 0:
            out[r] = u
        if u == INSECTA: out["insecte"] = 1
        if u == VERTEBRATA: out["vertebre"] = 1
        u = parent[u]
    cache[t] = out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lots", default="data/brut/lots")
    ap.add_argument("--sortie", default="data/prep")
    ap.add_argument("--graine", type=int, default=1234)
    ap.add_argument("--frac-inedites", type=float, default=0.05)
    ap.add_argument("--frac-vues", type=float, default=0.02)
    a = ap.parse_args()
    os.makedirs(a.sortie, exist_ok=True)
    t0 = time.time()
    st = collections.Counter()

    print("[taxo] chargement du taxdump 2018-12-01", flush=True)
    parent, rang, nom = charger_taxo(TAXO_2018)
    cache = {}

    # 1-3. lecture, filtre, lignée, fusion des doublons
    uniques = {}  # séquence -> [n_copies, Counter(espèce), Counter(taxid), première accession]
    fichiers = sorted(glob.glob(os.path.join(a.lots, "lot_*.tsv.gz")))
    assert fichiers, f"aucun lot dans {a.lots}"
    non_acgt = 0
    for i, fch in enumerate(fichiers):
        with gzip.open(fch, "rt") as f:
            for l in f:
                acc, tax, L, dfl, seq = l.rstrip("\n").split("\t")
                st["brut"] += 1; st["bases_brutes"] += int(L)
                if "_" in acc:
                    st["exclu_refseq"] += 1; continue
                if PTGS.search(dfl):
                    st["exclu_ptgs"] += 1; continue
                tax = int(tax)
                if tax not in parent:
                    # Taxon créé après 2018 : la séquence (publiée avant) sert au modèle A,
                    # mais elle n'a AUCUNE étiquette. L'étiqueter avec 2026 serait une fuite.
                    st["sans_etiquette_2018"] += 1
                    tax = 0
                lg = lignee(tax, parent, rang, cache)
                st["garde"] += 1; st["bases_gardees"] += len(seq)
                e = uniques.get(seq)
                if e is None:
                    e = uniques[seq] = [0, collections.Counter(), collections.Counter(), acc]
                e[0] += 1; e[1][lg["species"]] += 1; e[2][tax] += 1
        if i % 50 == 0:
            print(f"  {i+1}/{len(fichiers)} lots, {st['garde']:,} gardés, {len(uniques):,} uniques "
                  f"({time.time()-t0:.0f} s)", flush=True)

    st["uniques"] = len(uniques)
    st["bases_uniques"] = sum(len(s) for s in uniques)
    st["part_uniques"] = st["uniques"] / max(st["garde"], 1)

    # 4. découpage par espèce
    seqs = list(uniques.keys())
    rng = random.Random(a.graine)
    especes_par_genre = collections.defaultdict(set)
    for s in seqs:
        for sp in uniques[s][1]:
            if sp:
                especes_par_genre[lignee(sp, parent, rang, cache)["genus"]].add(sp)
    eligibles = sorted(sp for g, sps in especes_par_genre.items() if g and len(sps) >= 2 for sp in sps)
    inedites = set(rng.sample(eligibles, int(len(eligibles) * a.frac_inedites)))
    st["especes"] = len({sp for sps in especes_par_genre.values() for sp in sps})
    st["especes_eligibles_inedites"] = len(eligibles)
    st["especes_inedites"] = len(inedites)

    split = {}
    for s in seqs:
        # Anti-fuite strict : une séquence identique partagée avec une espèce inédite
        # part entièrement côté inédites, quel que soit son étiquetage majoritaire.
        if any(sp in inedites for sp in uniques[s][1]):
            split[s] = "val_inedites"
        elif rng.random() < a.frac_vues:
            split[s] = "val_vues"
        else:
            split[s] = "train"

    # 5. encodage + table de métadonnées
    voc = V.ecrire(os.path.join(a.sortie, "vocab.json"))
    table = V.table_octets()
    bos, eos = voc["bos_id"], voc["eos_id"]
    sorties = {k: open(os.path.join(a.sortie, f"{k}.bin"), "wb") for k in ("train", "val_vues", "val_inedites")}
    ordre = list(range(len(seqs))); rng.shuffle(ordre)
    with gzip.open(os.path.join(a.sortie, "sequences.tsv.gz"), "wt") as meta:
        meta.write("uid\tsplit\tn_copies\tn_especes\tlongueur\taccession\ttaxid\t" + "\t".join(RANGS)
                   + "\tinsecte\tvertebre\tsequence\n")
        for uid in ordre:
            s = seqs[uid]; n, esp, taxs, acc = uniques[s]
            tax = taxs.most_common(1)[0][0]
            lg = lignee(tax, parent, rang, cache)
            k = split[s]
            st[f"seq_{k}"] += 1; st[f"bases_{k}"] += len(s)
            if set(s) - set("ACGT"): non_acgt += 1
            ids = table[np.frombuffer(s.encode(), dtype=np.uint8)]
            sorties[k].write(bytes([bos])); sorties[k].write(ids.tobytes()); sorties[k].write(bytes([eos]))
            meta.write(f"{uid}\t{k}\t{n}\t{len(esp)}\t{len(s)}\t{acc}\t{tax}\t"
                       + "\t".join(str(lg[r]) for r in RANGS)
                       + f"\t{lg['insecte']}\t{lg['vertebre']}\t{s}\n")
    for f in sorties.values(): f.close()
    st["uniques_avec_non_acgt"] = non_acgt
    st["duree_s"] = round(time.time() - t0, 1)
    json.dump(dict(st), open(os.path.join(a.sortie, "stats.json"), "w"), indent=1)
    print(json.dumps(dict(st), indent=1))


if __name__ == "__main__":
    main()
