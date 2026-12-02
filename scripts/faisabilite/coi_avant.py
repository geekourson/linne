"""Échantillon d'espèces reclassées : combien avaient des séquences COI dans GenBank publiées avant 2019 ?"""
import json, random, sys, time, urllib.parse, urllib.request

moved = json.load(open(sys.argv[1]))
n = int(sys.argv[2]); random.seed(1234)
sample = random.sample(moved, n)
URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=nuccore&retmode=json&term="
COI = '(COI[gene] OR COX1[gene] OR CO1[gene] OR "cytochrome oxidase subunit 1"[All Fields] OR "cytochrome c oxidase subunit I"[All Fields])'

def count(term):
    for _ in range(4):
        try:
            with urllib.request.urlopen(URL + urllib.parse.quote(term), timeout=30) as r:
                return int(json.load(r)["esearchresult"]["count"])
        except Exception:
            time.sleep(2)
    return -1

res = []
for t_old, t_new, old, new, kind, fam in sample:
    avant = count(f"txid{t_new}[Organism:exp] AND {COI} AND 1980/01/01:2018/12/01[PDAT]")
    time.sleep(0.4)
    total = count(f"txid{t_new}[Organism:exp] AND {COI}")
    time.sleep(0.4)
    res.append(dict(old=old, new=new, kind=kind, avant2019=avant, total=total))
    print(f"{avant:5d} {total:5d}  {old} -> {new}", flush=True)
json.dump(res, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
ok = [r for r in res if r["avant2019"] >= 0]
for seuil in (1, 3, 5):
    print(f">= {seuil} COI avant 2019 : {sum(r['avant2019'] >= seuil for r in ok)}/{len(ok)}")
