"""Outils communs aux évaluations : chargement, génération avec cache KV, embeddings, perte par séquence.

Aucune modification de l'architecture : on relit les poids de model.LinneGPT et on refait
la même passe avant, en gardant simplement les clés et valeurs déjà calculées
(cache KV). La génération passe ainsi de O(T²) à O(T) passes de couche.
Le test `tests/test_outils.py` vérifie que les logits sont identiques à ceux de la passe
avant normale.
"""
import gzip, json, math, os

# Ordre des cartes aligné sur nvidia-smi. Pour viser une carte précise : CUDA_VISIBLE_DEVICES=N.
# LINNE_GPU (facultatif) : fragment du nom de carte exigé, par exemple LINNE_GPU=3090 ; le
# script s'arrête si la carte visible n'a pas ce nom (garde-fou contre une carte partagée).
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import torch
import torch.nn.functional as F

from model import LinneGPT, ModelConfig, apply_rope
import vocab as V

BASES4 = "ACGT"
STOPS_INV = {"TAA", "TAG"}                  # code mitochondrial des invertébrés (table 5)
STOPS_VERT = {"TAA", "TAG", "AGA", "AGG"}   # code mitochondrial des vertébrés (table 2)


def appareil():
    if torch.cuda.is_available():
        nom = torch.cuda.get_device_name(0)
        attendu = os.environ.get("LINNE_GPU")
        assert not attendu or attendu in nom, f"GPU inattendu : {nom} (LINNE_GPU={attendu})"
        return "cuda"
    return "cpu"


def charger(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**ck["model_config"])
    m = LinneGPT(cfg).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def encoder(seq):
    t = V.table_octets()
    return [V.STOI["<bos>"]] + t[np.frombuffer(seq.encode(), dtype=np.uint8)].tolist()


def decoder(ids):
    out = []
    for i in ids:
        if i == V.STOI["<eos>"]:
            break
        tok = V.ITOS[i]
        if len(tok) == 1:
            out.append(tok)
    return "".join(out)


@torch.no_grad()
def generer(m, amorces, n_max, temperature=1.0, graine=0, lot=256):
    """Génère par lots, avec un cache KV. `amorces` : liste de listes d'ids (toutes de même longueur).

    Renvoie la liste des chaînes générées (amorce comprise, sans <bos>, coupée au premier <eos>).
    """
    dev = next(m.parameters()).device
    g = torch.Generator(device=dev).manual_seed(graine)
    cfg = m.cfg
    H, D = cfg.n_head, cfg.n_embd // cfg.n_head
    sorties = []
    for d0 in range(0, len(amorces), lot):
        idx = torch.tensor(amorces[d0:d0 + lot], device=dev)
        B, T0 = idx.shape
        Tmax = min(cfg.block_size, T0 + n_max)
        K = [torch.empty(B, H, Tmax, D, device=dev, dtype=torch.bfloat16) for _ in m.blocks]
        Vc = [torch.empty_like(k) for k in K]
        fini = torch.zeros(B, dtype=torch.bool, device=dev)
        x_ids = idx
        pos = 0
        tous = [idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            while pos + x_ids.shape[1] <= Tmax:
                T = x_ids.shape[1]
                x = m.tok_emb(x_ids)
                cos, sin = m.rope_cos[pos:pos + T], m.rope_sin[pos:pos + T]
                for li, blk in enumerate(m.blocks):
                    a = blk.attn
                    h = blk.norm_attn(x)
                    q, k, v = a.qkv(h).split(cfg.n_embd, dim=2)
                    q = apply_rope(q.view(B, T, H, D).transpose(1, 2), cos, sin)
                    k = apply_rope(k.view(B, T, H, D).transpose(1, 2), cos, sin)
                    v = v.view(B, T, H, D).transpose(1, 2)
                    K[li][:, :, pos:pos + T] = k
                    Vc[li][:, :, pos:pos + T] = v
                    kk, vv = K[li][:, :, :pos + T], Vc[li][:, :, :pos + T]
                    if T > 1:
                        y = F.scaled_dot_product_attention(q, kk, vv, is_causal=True)
                    else:
                        y = F.scaled_dot_product_attention(q, kk, vv)
                    x = x + a.proj(y.transpose(1, 2).reshape(B, T, cfg.n_embd))
                    x = x + blk.mlp(blk.norm_mlp(x))
                logits = m.lm_head(m.norm_final(x[:, -1])).float()
                pos += T
                if pos >= Tmax:
                    break
                if temperature == 0:
                    nxt = logits.argmax(-1, keepdim=True)
                else:
                    nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=g)
                nxt = torch.where(fini[:, None], torch.full_like(nxt, V.STOI["<eos>"]), nxt)
                fini |= nxt[:, 0] == V.STOI["<eos>"]
                tous.append(nxt)
                x_ids = nxt
                if bool(fini.all()):
                    break
        ids = torch.cat(tous, 1).tolist()
        sorties += [decoder(r[1:]) for r in ids]
    return sorties


@torch.no_grad()
def perte_par_sequence(m, seqs, lot=64):
    """Perte moyenne (bits par base) de chaque séquence, lue seule depuis <bos>, tronquée au contexte."""
    dev = next(m.parameters()).device
    out = []
    for d0 in range(0, len(seqs), lot):
        enc = [encoder(s)[:m.cfg.block_size] for s in seqs[d0:d0 + lot]]
        L = max(map(len, enc))
        x = torch.zeros(len(enc), L, dtype=torch.long)
        for i, e in enumerate(enc):
            x[i, :len(e)] = torch.tensor(e)
        x = x.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits, _ = m(x)
        lp = F.log_softmax(logits[:, :-1].float(), -1).gather(-1, x[:, 1:, None])[..., 0]
        for i, e in enumerate(enc):
            n = len(e) - 1
            out.append(float(-lp[i, :n].mean()) / math.log(2))
    return out


@torch.no_grad()
def embeddings(m, seqs, lot=64, couche=None):
    """Embedding moyen (sur les positions de la séquence) de l'avant-dernière normalisation."""
    dev = next(m.parameters()).device
    out = []
    for d0 in range(0, len(seqs), lot):
        enc = [encoder(s)[:m.cfg.block_size] for s in seqs[d0:d0 + lot]]
        L = max(map(len, enc))
        x = torch.zeros(len(enc), L, dtype=torch.long)
        masque = torch.zeros(len(enc), L)
        for i, e in enumerate(enc):
            x[i, :len(e)] = torch.tensor(e); masque[i, 1:len(e)] = 1
        x, masque = x.to(dev), masque.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h = m.tok_emb(x)
            cos, sin = m.rope_cos[:L], m.rope_sin[:L]
            blocs = m.blocks if couche is None else m.blocks[:couche]
            for b in blocs:
                h = b(h, cos, sin)
            h = m.norm_final(h).float()
        e = (h * masque[..., None]).sum(1) / masque.sum(1, keepdim=True)
        out.append(F.normalize(e, dim=-1).cpu())
    return torch.cat(out)


def lire_meta(chemin, splits=None, champs_seq=True):
    """Itère sur sequences.tsv.gz -> dict par ligne."""
    with gzip.open(chemin, "rt") as f:
        tete = f.readline().rstrip("\n").split("\t")
        for l in f:
            v = l.rstrip("\n").split("\t")
            if splits and v[1] not in splits:
                continue
            d = dict(zip(tete, v))
            for k in ("uid", "n_copies", "n_especes", "longueur", "taxid", "phylum", "class", "order",
                      "family", "genus", "species", "insecte", "vertebre"):
                d[k] = int(d[k])
            yield d


# ---------------------------------------------------------------------------
# Mesures sur les séquences (C4, C5, C6) — aucune ne sert à l'entraînement.
# ---------------------------------------------------------------------------

def codons(seq, cadre):
    return [seq[i:i + 3] for i in range(cadre, len(seq) - 2, 3)]


def cadres_ouverts(seq, stops):
    """Cadres de lecture (0, 1, 2) sans aucun codon stop ; les codons non-ACGT sont ignorés."""
    return [c for c in range(3) if not any(cd in stops for cd in codons(seq, c))]


def composition(seqs):
    c = np.zeros(4)
    for s in seqs:
        for i, b in enumerate(BASES4):
            c[i] += s.count(b)
    return c / max(c.sum(), 1)


def kl(p, q, eps=1e-9):
    p, q = np.asarray(p) + eps, np.asarray(q) + eps
    p, q = p / p.sum(), q / q.sum()
    return float((p * np.log(p / q)).sum())


def periodicite3(seqs):
    """Force de la périodicité 3, indépendante du cadre (précisée dans JOURNAL.md avant la mesure).

    Pour chaque séquence, on calcule la composition en bases selon la position modulo 3, et on
    somme les écarts quadratiques à sa composition globale : S = Σ_p Σ_b (f_{b,p} - f_b)².
    Cette statistique est invariante par décalage du cadre : elle ne suppose pas de connaître le
    cadre de lecture. Elle vaut ~0 pour une séquence sans structure en triplets. On renvoie la moyenne.
    """
    vals = []
    for s in seqs:
        if len(s) < 60:
            continue
        a = np.frombuffer(s.encode(), dtype=np.uint8)
        tot = np.array([(a == ord(b)).mean() for b in BASES4])
        S = 0.0
        for p in range(3):
            sub = a[p::3]
            f = np.array([(sub == ord(b)).mean() for b in BASES4])
            S += ((f - tot) ** 2).sum()
        vals.append(S)
    return float(np.mean(vals)) if vals else float("nan")


def freq_aga(seq, cadre, debut=0):
    """Fréquence des codons AGA+AGG parmi les codons ACGT, dans le cadre donné, à partir de `debut`."""
    k0 = max(0, (debut - cadre + 2) // 3)
    cs = [c for c in codons(seq, cadre)[k0:] if set(c) <= set(BASES4)]
    if not cs:
        return float("nan")
    return sum(c in ("AGA", "AGG") for c in cs) / len(cs)


def auroc(scores_pos, scores_neg):
    """AUROC par Mann-Whitney, ex-aequo comptés pour moitié. Score haut = classe positive."""
    p = np.asarray(scores_pos, dtype=np.float64); n = np.asarray(scores_neg, dtype=np.float64)
    tout = np.concatenate([p, n])
    ordre = tout.argsort(kind="mergesort")
    rangs = np.empty(len(tout)); rangs[ordre] = np.arange(1, len(tout) + 1)
    # rangs moyens pour les ex-aequo
    _, inv, cnt = np.unique(tout, return_inverse=True, return_counts=True)
    somme = np.bincount(inv, weights=rangs); rangs = (somme / cnt)[inv]
    return float((rangs[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def requetes(meta, split, n_max, graine=1234, filtre=None):
    """Tirage déterministe de requêtes étiquetées (genre connu) dans un split."""
    ds = [d for d in lire_meta(meta, splits={split}) if d["genus"] and (filtre is None or filtre(d))]
    rng = np.random.default_rng(graine)
    if len(ds) > n_max:
        ds = [ds[i] for i in sorted(rng.choice(len(ds), n_max, replace=False))]
    return ds


def charger_b(chemin, device):
    from modele_b import ModeleB, RANGS_B
    ck = torch.load(chemin, map_location=device, weights_only=False)
    mb = ModeleB(ModelConfig(**ck["model_config"]), ck["n_classes"], ck.get("couche_taxons", 0),
                ck.get("masquer", False)).to(device)
    mb.load_state_dict(ck["modele"]); mb.eval()
    cl = {r: {int(k): v for k, v in ck["classes"][r].items()} for r in RANGS_B}
    return mb, cl, ck


def lots_b(ds, cl, device, taille=64):
    import entrainer_b as EB
    for i in range(0, len(ds), taille):
        yield ds[i:i + taille], EB.lot(ds[i:i + taille], cl, device)
