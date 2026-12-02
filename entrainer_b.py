"""Entraîne le modèle B à partir du meilleur checkpoint du modèle A.

    # B principal (C8, C10) : toutes les étiquettes d'entraînement
    python3 entrainer_b.py --ckpt-a checkpoints/linne50m_r1_best.pt --nom b_principal
    # B d'un pli de C11 : les espèces d'insectes du pli k n'apparaissent JAMAIS
    python3 entrainer_b.py --ckpt-a ... --nom b_pli0 --exclure-pli 0

Données : séquences d'entraînement uniques ayant au moins un rang connu en 2018, plafonnées à
20 séquences par espèce (graine 1234) pour que les espèces sur-séquencées ne dominent pas.
Les plis de C11 sont tirés une fois pour toutes (plis_c11.json, graine 1234) parmi les espèces
d'insectes éligibles.
"""
import argparse, collections, json, math, os, random, time

import os as _os
_os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import outils as O  # fixe CUDA_DEVICE_ORDER avant torch
import numpy as np
import torch

from model import ModelConfig
from modele_b import ModeleB, RANGS_B
import vocab as V

PLAFOND_ESPECE = 20


def plis_c11(meta, chemin, k=5):
    """Répartition fixe des espèces d'insectes (taxid d'espèce 2018 non nul) en k plis."""
    if os.path.exists(chemin):
        return {int(s): p for s, p in json.load(open(chemin)).items()}
    esp = sorted({d["species"] for d in O.lire_meta(meta, splits={"train"}) if d["insecte"] and d["species"]})
    rng = random.Random(1234); rng.shuffle(esp)
    plis = {s: i % k for i, s in enumerate(esp)}
    json.dump({str(s): p for s, p in plis.items()}, open(chemin, "w"))
    return plis


def charger_donnees(meta, exclure_pli, plis, val_n=4000, plafond=PLAFOND_ESPECE):
    rng = random.Random(1234)
    par_espece = collections.defaultdict(list)
    val = []
    for d in O.lire_meta(meta, splits={"train", "val_vues"}):
        if not d["order"] and not d["family"] and not d["genus"]:
            continue
        if d["split"] == "val_vues":
            val.append(d); continue
        if exclure_pli is not None and plis.get(d["species"]) == exclure_pli:
            continue
        par_espece[d["species"] or -d["uid"]].append(d)
    train = []
    for sp, ds in par_espece.items():
        rng.shuffle(ds)
        train += ds[:plafond]
    rng.shuffle(train); rng.shuffle(val)
    return train, val[:val_n]


def classes(train):
    cl = {}
    for r in RANGS_B:
        tax = sorted({d[r] for d in train if d[r]})
        cl[r] = {t: i + 1 for i, t in enumerate(tax)}   # 0 = inconnu
    return cl


def lot(ds, cl, device, max_bases=1020, multiple=1):
    enc = [O.encoder(d["sequence"][:max_bases]) + [V.STOI["<eos>"]] for d in ds]
    L = max(map(len, enc)) + 2
    L = -(-L // multiple) * multiple   # D-012 : longueurs arrondies, pour limiter les recompilations
    ids = torch.zeros(len(enc), L, dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, :len(e)] = torch.tensor(e)
    lon = torch.tensor([len(e) for e in enc])
    et = {r: torch.tensor([cl[r].get(d[r], 0) for d in ds]) for r in RANGS_B}
    return ids.to(device), lon.to(device), {r: v.to(device) for r, v in et.items()}


@torch.no_grad()
def initialiser_prototypes(mb, par_genre, train, cl, dev, n_max, echelle):
    """D-013 : chaque ligne de tête = échelle x direction moyenne des états cachés (normalisés) des
    séquences de la classe, à la position où la classe est prédite, sachant les vrais parents.
    B commence ainsi en classifieur au centroïde (cosinus), qui reconnaît un genre dès un exemple."""
    t0 = time.time(); rng = random.Random(4321)
    ds = []
    for g in sorted(par_genre):
        ds += rng.sample(par_genre[g], min(n_max, len(par_genre[g])))
    sommes = {r: torch.zeros(len(cl[r]) + 1, mb.tronc.cfg.n_embd, device=dev) for r in RANGS_B}
    mb.eval(); normes = []
    for i in range(0, len(ds), 128):
        ids, lon, et = lot(ds[i:i + 128], cl, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, p_eos = mb.caches(ids, lon, et["order"], et["family"])
        ar = torch.arange(len(lon), device=dev)
        for k, r in enumerate(RANGS_B):
            hk = h[ar, p_eos + k].float()
            normes.append(hk.norm(dim=-1).cpu())
            v = torch.nn.functional.normalize(hk, dim=-1)
            m = et[r] > 0
            sommes[r].index_add_(0, et[r][m], v[m])
    norme_h = float(torch.cat(normes).median())
    for r in RANGS_B:
        W = mb.tetes[r].weight
        ok = sommes[r].norm(dim=1) > 0
        W[ok] = (echelle / norme_h * torch.nn.functional.normalize(sommes[r][ok], dim=-1)).to(W.dtype)
        print(f"[B] prototypes {r} : {int(ok.sum()):,} classes sur {len(ok) - 1:,}", flush=True)
    # la tête lit h non normalisé : l'échelle est divisée par la norme médiane de h,
    # pour que le logit vaille environ « échelle x cosinus »
    print(f"[B] prototypes calculés sur {len(ds):,} séquences, norme médiane de h {norme_h:.1f} ({time.time() - t0:.0f} s)", flush=True)
    mb.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--nom", required=True)
    ap.add_argument("--meta", default="data/prep/sequences.tsv.gz")
    ap.add_argument("--exclure-pli", type=int)
    ap.add_argument("--pas", type=int, default=12000)
    ap.add_argument("--lot", type=int, default=24)   # 48 sature les 24 Go sans torch.compile (mesuré)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--chauffe", type=int, default=200)
    ap.add_argument("--sortie", default="checkpoints")
    ap.add_argument("--log-dir", default="logs/runs")
    # D-012 (toutes désactivées par défaut = recette d'origine)
    ap.add_argument("--geler", type=int, default=0, help="couches basses gelées ; taxons injectés à cette couche")
    ap.add_argument("--mult-lr-taxons", type=float, default=1.0, help="multiplicateur de lr des têtes et embeddings de taxons")
    ap.add_argument("--compiler", action="store_true")
    ap.add_argument("--plafond", type=int, default=PLAFOND_ESPECE)
    ap.add_argument("--max-secondes", type=float, default=0, help="arrêt anticipé (expériences de D-012)")
    ap.add_argument("--eval-chaque", type=int, default=1000)
    # D-013
    ap.add_argument("--masquer", action="store_true", help="softmax hiérarchique (famille | ordre, genre | famille)")
    ap.add_argument("--equilibrer-genres", action="store_true", help="lots tirés uniformément par genre")
    ap.add_argument("--prototypes", type=int, default=0, help="D-013 : tête initialisée par les prototypes (N séquences max par genre)")
    ap.add_argument("--echelle-proto", type=float, default=20.0)
    a = ap.parse_args()
    torch.manual_seed(1234)
    dev = O.appareil()
    plis = plis_c11(a.meta, os.path.join(os.path.dirname(a.meta), "plis_c11.json"))
    train, val = charger_donnees(a.meta, a.exclure_pli, plis, plafond=a.plafond)
    cl = classes(train)
    print(f"[B] {len(train):,} séquences d'entraînement, {len(val)} de validation | classes "
          + ", ".join(f"{r} {len(cl[r])}" for r in RANGS_B), flush=True)

    ck = torch.load(a.ckpt_a, map_location=dev, weights_only=False)
    cfg = ModelConfig(**ck["model_config"])
    mb = ModeleB(cfg, {r: len(cl[r]) + 1 for r in RANGS_B}, a.geler, a.masquer).to(dev)
    mb.tronc.load_state_dict(ck["model"])
    if a.masquer:
        conflits = 0
        for enfant, parent, buf in (("family", "order", mb.parent_famille), ("genus", "family", mb.parent_genre)):
            vus = collections.defaultdict(collections.Counter)
            for d in train:
                if d[enfant]:
                    vus[d[enfant]][d[parent]] += 1
            for t, c in vus.items():
                conflits += len(c) > 1
                buf[cl[enfant][t]] = cl[parent].get(c.most_common(1)[0][0], 0)
        print(f"[B] softmax hiérarchique : {conflits} taxons à plusieurs parents (parent majoritaire gardé)", flush=True)
    par_genre = collections.defaultdict(list)
    for d in train:
        if d["genus"]:
            par_genre[d["genus"]].append(d)
    liste_genres = sorted(par_genre)
    rng_eq = random.Random(1234)
    if a.prototypes:
        initialiser_prototypes(mb, par_genre, train, cl, dev, a.prototypes, a.echelle_proto)
    p_tax = [p for n, p in mb.named_parameters() if not n.startswith("tronc.") and p.requires_grad]
    p_tronc = [p for n, p in mb.named_parameters() if n.startswith("tronc.") and p.requires_grad]
    groupes = [dict(params=p_tronc, mult=1.0), dict(params=p_tax, mult=a.mult_lr_taxons)]
    opt = torch.optim.AdamW(groupes, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    print(f"[B] paramètres entraînés : tronc {sum(p.numel() for p in p_tronc):,}, taxons {sum(p.numel() for p in p_tax):,}"
          f" | gel {a.geler} couches | mult lr taxons {a.mult_lr_taxons} | compile {a.compiler}", flush=True)
    fwd = torch.compile(mb) if a.compiler else mb
    mult = 128 if a.compiler else 1
    ctx = torch.autocast("cuda", dtype=torch.bfloat16)
    os.makedirs(a.log_dir, exist_ok=True)
    journal = open(os.path.join(a.log_dir, f"{a.nom}_metrics.csv"), "w")
    journal.write("pas,perte,perte_ordre,perte_famille,perte_genre,perte_adn,val_exact_genre,lr,sec\n")
    t0 = time.time(); i0 = 0
    for pas in range(1, a.pas + 1):
        lr = a.lr * min(1, pas / a.chauffe) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, pas / a.pas))))
        for g in opt.param_groups:
            g["lr"] = lr * g["mult"]
        if a.equilibrer_genres:
            choix = [rng_eq.choice(par_genre[rng_eq.choice(liste_genres)]) for _ in range(a.lot)]
        else:
            if i0 + a.lot > len(train):
                random.Random(pas).shuffle(train); i0 = 0
            choix = train[i0:i0 + a.lot]; i0 += a.lot
        ids, lon, et = lot(choix, cl, dev, multiple=mult)
        with ctx:
            o = fwd(ids, lon, et)
        opt.zero_grad(set_to_none=True)
        o["perte"].backward()
        torch.nn.utils.clip_grad_norm_(mb.parameters(), 1.0)
        opt.step()
        fin = pas == a.pas or (a.max_secondes and time.time() - t0 > a.max_secondes)
        if pas % 100 == 0 or fin:
            ex = ""
            if pas % a.eval_chaque == 0 or fin:
                mb.eval(); bons = n = 0
                for v0 in range(0, len(val), 64):
                    vd = [d for d in val[v0:v0 + 64]]
                    ids_v, lon_v, et_v = lot(vd, cl, dev)
                    with ctx:
                        p = mb.predire(ids_v, lon_v)
                    msk = et_v["genus"] > 0
                    bons += int((p["genus"][msk] == et_v["genus"][msk]).sum()); n += int(msk.sum())
                mb.train(); ex = f"{bons / max(n, 1):.4f}"
            print(f"pas {pas:>6} | perte {o['perte'].item():.4f} | ordre {o['perte_order'].item():.3f} "
                  f"famille {o['perte_family'].item():.3f} genre {o['perte_genus'].item():.3f} "
                  f"adn {o['perte_adn'].item():.3f} | val genre {ex or '-'} | {time.time()-t0:.0f} s", flush=True)
            journal.write(f"{pas},{o['perte'].item():.5f},{o['perte_order'].item():.5f},{o['perte_family'].item():.5f},"
                          f"{o['perte_genus'].item():.5f},{o['perte_adn'].item():.5f},{ex},{lr:.3e},{time.time()-t0:.0f}\n")
            journal.flush()
        if fin:
            break
    os.makedirs(a.sortie, exist_ok=True)
    chemin = os.path.join(a.sortie, f"{a.nom}.pt")
    torch.save(dict(modele=mb.state_dict(), model_config=ck["model_config"],
                    n_classes=mb.n_classes, classes={r: {str(k): v for k, v in cl[r].items()} for r in RANGS_B},
                    ckpt_a=a.ckpt_a, exclure_pli=a.exclure_pli, pas=pas, couche_taxons=a.geler, masquer=a.masquer,
                    recette=vars(a)), chemin)
    print(f"[B] sauvegardé : {chemin} ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
