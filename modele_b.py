"""Modèle B : le tronc du modèle A, qui apprend à écrire la taxonomie 2018 après la séquence.

Disposition d'une ligne :   <bos> A C G T ... <eos> [ORDRE] [FAMILLE]
  - à la position <eos>     on prédit l'ordre    (tête « ordre »)
  - à la position [ORDRE]   on prédit la famille (tête « famille »)
  - à la position [FAMILLE] on prédit le genre   (tête « genre »)
C'est exactement « produire les tokens ordre > famille > genre après la séquence »
(CROYANCES.md), avec un vocabulaire de taxons séparé : un logit de 60 000 genres sur
chaque base coûterait 2 500 fois plus que les 24 tokens d'ADN, pour rien.
La perte de prédiction des bases est conservée, pour que B n'oublie pas ce que A sait.
Les rangs inconnus (0) sont ignorés dans la perte.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import LinneGPT, ModelConfig

RANGS_B = ("order", "family", "genus")


class ModeleB(nn.Module):
    def __init__(self, cfg: ModelConfig, n_classes: dict, couche_taxons: int = 0, masquer: bool = False):
        """couche_taxons = k > 0 (D-012) : les couches 0..k-1 du tronc sont gelées et calculées sans
        gradient ; les embeddings de taxons remplacent les états cachés des positions [ORDRE] et
        [FAMILLE] à l'entrée de la couche k. k = 0 : comportement d'origine (injection en entrée)."""
        super().__init__()
        self.tronc = LinneGPT(cfg)
        self.couche_taxons = couche_taxons
        # D-013 : softmax hiérarchique. La famille n'est choisie que parmi celles de l'ordre donné,
        # le genre parmi ceux de la famille donnée (parents tirés de la taxonomie 2018 de l'entraînement).
        # Un parent inconnu (0) ne restreint rien.
        self.masquer = masquer
        if masquer:
            self.register_buffer("parent_famille", torch.zeros(n_classes["family"], dtype=torch.long))
            self.register_buffer("parent_genre", torch.zeros(n_classes["genus"], dtype=torch.long))
        for b in self.tronc.blocks[:couche_taxons]:
            b.requires_grad_(False)
        if couche_taxons:
            self.tronc.tok_emb.requires_grad_(False)
        d = cfg.n_embd
        self.n_classes = dict(n_classes)
        self.emb_ordre = nn.Embedding(n_classes["order"], d)
        self.emb_famille = nn.Embedding(n_classes["family"], d)
        self.tetes = nn.ModuleDict({r: nn.Linear(d, n_classes[r], bias=False) for r in RANGS_B})
        for e in (self.emb_ordre, self.emb_famille):
            nn.init.normal_(e.weight, std=0.02)
        for t in self.tetes.values():
            nn.init.normal_(t.weight, std=0.02)

    def caches(self, ids, longueurs, ordre, famille):
        """ids (B, T) : <bos> séquence <eos> puis remplissage ; longueurs = position de <eos> + 1."""
        m = self.tronc
        B, T = ids.shape
        p_eos = longueurs - 1
        ar = torch.arange(B, device=ids.device)
        cos, sin = m.rope_cos[:T], m.rope_sin[:T]
        k = self.couche_taxons
        with torch.no_grad() if k else torch.enable_grad():
            x = m.tok_emb(ids)
            for b in m.blocks[:k]:
                x = b(x, cos, sin)
        # on insère les embeddings de taxons juste après <eos> (en entrée, ou à l'entrée de la couche k)
        x = x.clone()
        x[ar, p_eos + 1] = self.emb_ordre(ordre).to(x.dtype)
        x[ar, p_eos + 2] = self.emb_famille(famille).to(x.dtype)
        for b in m.blocks[k:]:
            x = b(x, cos, sin)
        return m.norm_final(x), p_eos

    def forward(self, ids, longueurs, etiquettes, poids_adn=1.0):
        """etiquettes : dict rang -> (B,) indices de classe (0 = inconnu, ignoré)."""
        h, p_eos = self.caches(ids, longueurs, etiquettes["order"].clamp(min=0),
                               etiquettes["family"].clamp(min=0))
        B = ids.shape[0]
        ar = torch.arange(B, device=ids.device)
        out = {}
        logits = {}
        for k, r in enumerate(RANGS_B):
            lg = self.tetes[r](h[ar, p_eos + k]).float()
            lg = self._masque(r, lg, etiquettes)
            logits[r] = lg
            y = etiquettes[r].masked_fill(etiquettes[r] == 0, -1)
            out[f"perte_{r}"] = F.cross_entropy(lg, y, ignore_index=-1)
        # perte ADN sur les positions de la séquence seulement
        lg_adn = self.tronc.lm_head(h[:, :-1]).float()
        cible = ids[:, 1:].clone()
        pos = torch.arange(ids.shape[1] - 1, device=ids.device)[None]
        cible[pos >= (longueurs[:, None] - 1)] = -1
        out["perte_adn"] = F.cross_entropy(lg_adn.reshape(-1, lg_adn.size(-1)), cible.reshape(-1), ignore_index=-1)
        out["perte"] = sum(out[f"perte_{r}"] for r in RANGS_B) + poids_adn * out["perte_adn"]
        out["logits"] = logits
        return out

    def _masque(self, r, lg, etiquettes):
        if not self.masquer or r == "order":
            return lg
        parent, donne = ((self.parent_famille, etiquettes["order"]) if r == "family"
                         else (self.parent_genre, etiquettes["family"]))
        donne = donne.clamp(min=0)
        ok = (parent[None, :] == donne[:, None]) | (donne[:, None] == 0)
        ok[:, 0] = False          # la classe 0 (inconnu) n'est jamais une réponse
        return lg.masked_fill(~ok, -1e4)

    @torch.no_grad()
    def log_proba_chaine(self, ids, longueurs, etiquettes):
        """log P(ordre, famille, genre annoncés | séquence), par forçage. Renvoie (B,) et le détail."""
        o = self.forward(ids, longueurs, etiquettes, poids_adn=0.0)
        tot = 0
        det = {}
        for r in RANGS_B:
            lp = F.log_softmax(o["logits"][r], -1)
            y = etiquettes[r].clamp(min=0)
            v = lp.gather(1, y[:, None])[:, 0]
            v = torch.where(etiquettes[r] > 0, v, torch.zeros_like(v))
            det[r] = v; tot = tot + v
        return tot, det

    @torch.no_grad()
    def predire(self, ids, longueurs):
        """Prédiction gloutonne : ordre, puis famille sachant l'ordre, puis genre. Renvoie classes et probabilités."""
        B = ids.shape[0]
        z = torch.zeros(B, dtype=torch.long, device=ids.device)
        et = {"order": z, "family": z, "genus": z}
        o = self.forward(ids, longueurs, et, poids_adn=0.0)
        po = F.softmax(o["logits"]["order"], -1); ordre = po.argmax(-1)
        et = {"order": ordre, "family": z, "genus": z}
        o = self.forward(ids, longueurs, et, poids_adn=0.0)
        pf = F.softmax(o["logits"]["family"], -1); fam = pf.argmax(-1)
        et = {"order": ordre, "family": fam, "genus": z}
        o = self.forward(ids, longueurs, et, poids_adn=0.0)
        pg = F.softmax(o["logits"]["genus"], -1); gen = pg.argmax(-1)
        return dict(order=ordre, family=fam, genus=gen,
                    p_order=po.max(-1).values, p_family=pf.max(-1).values, p_genus=pg.max(-1).values,
                    probas_genre=pg)
