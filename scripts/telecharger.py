"""Télécharge le corpus COI (GenBank, Metazoa, publié avant le 2018-12-01) par lots reprenables.

Chaque lot devient un fichier data/brut/lots/lot_NNNNNNN.tsv.gz, dont chaque ligne contient :
    accession.version  taxid  longueur  définition  séquence

On utilise le format TSeq XML parce qu'il contient le taxid. Le FASTA ne le contient pas.
On envoie une seule requête à la fois et on respecte la limite de 3 requêtes par seconde de NCBI.
L'outil s'identifie avec tool=linne, sans adresse e-mail.

    python3 scripts/telecharger.py --max 20000        # échantillon de validation
    python3 scripts/telecharger.py                    # corpus complet (heures creuses NCBI)
"""
import argparse, gzip, io, json, os, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
COI = ('(COI[gene] OR COX1[gene] OR CO1[gene] OR "cytochrome oxidase subunit 1"[All Fields] '
       'OR "cytochrome c oxidase subunit I"[All Fields])')
REQUETE = f"txid33208[Organism:exp] AND {COI} AND 1980/01/01:2018/12/01[PDAT] AND 400:2000[SLEN]"


def appel(endpoint, params, tentatives=6):
    params = dict(params, tool="linne")
    data = urllib.parse.urlencode(params).encode()
    for k in range(tentatives):
        try:
            with urllib.request.urlopen(EUTILS + endpoint, data=data, timeout=300) as r:
                return r.read()
        except Exception as e:  # réseau, 429, 5xx : on attend et on recommence
            attente = 5 * 2 ** k
            print(f"  ! {endpoint} : {e!r}, nouvel essai dans {attente} s", file=sys.stderr, flush=True)
            time.sleep(attente)
    raise RuntimeError(f"{endpoint} : échec après {tentatives} tentatives")


def esearch():
    r = json.loads(appel("esearch.fcgi", dict(db="nuccore", term=REQUETE, usehistory="y",
                                              retmax=0, retmode="json")))["esearchresult"]
    return int(r["count"]), r["webenv"], r["querykey"]


def parse_tseq(xml_bytes):
    out = []
    for _, el in ET.iterparse(io.BytesIO(xml_bytes), events=("end",)):
        if el.tag == "TSeq":
            acc = el.findtext("TSeq_accver")
            tax = el.findtext("TSeq_taxid")
            seq = (el.findtext("TSeq_sequence") or "").upper()
            dfl = (el.findtext("TSeq_defline") or "").replace("\t", " ")
            if acc and tax and seq:
                out.append((acc, int(tax), len(seq), dfl, seq))
            el.clear()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sortie", default="data/brut/lots")
    ap.add_argument("--lot", type=int, default=5000)
    ap.add_argument("--max", type=int, default=0, help="0 = tout")
    a = ap.parse_args()
    os.makedirs(a.sortie, exist_ok=True)

    total, webenv, qk = esearch()
    cible = min(total, a.max) if a.max else total
    meta = dict(requete=REQUETE, total=total, cible=cible, webenv_date=time.strftime("%FT%TZ", time.gmtime()))
    json.dump(meta, open(os.path.join(a.sortie, "_requete.json"), "w"), indent=1)
    print(f"esearch : {total} enregistrements, cible {cible}", flush=True)

    t0 = time.time(); faits = 0
    for debut in range(0, cible, a.lot):
        f = os.path.join(a.sortie, f"lot_{debut:07d}.tsv.gz")
        if os.path.exists(f):
            continue
        n = min(a.lot, cible - debut)
        for essai in range(3):
            xml = appel("efetch.fcgi", dict(db="nuccore", query_key=qk, WebEnv=webenv,
                                            retstart=debut, retmax=n, rettype="fasta", retmode="xml"))
            try:
                recs = parse_tseq(xml); break
            except ET.ParseError as e:
                # Session WebEnv expirée ou réponse tronquée : on refait l'esearch.
                print(f"  ! XML illisible au lot {debut} ({e}), nouvelle session", file=sys.stderr, flush=True)
                total, webenv, qk = esearch(); time.sleep(2)
        else:
            raise RuntimeError(f"lot {debut} illisible")
        if len(recs) < n * 0.98:
            print(f"  ! lot {debut} : {len(recs)}/{n} enregistrements", file=sys.stderr, flush=True)
        tmp = f + ".tmp"
        with gzip.open(tmp, "wt") as g:
            for acc, tax, L, dfl, seq in recs:
                g.write(f"{acc}\t{tax}\t{L}\t{dfl}\t{seq}\n")
        os.replace(tmp, f)
        faits += len(recs)
        dt = time.time() - t0
        print(f"{debut + n:>8d}/{cible}  {faits / dt:6.0f} enr/s  reste ~{(cible - debut - n) / max(faits / dt, 1) / 60:5.1f} min",
              flush=True)
        time.sleep(0.4)


if __name__ == "__main__":
    main()
