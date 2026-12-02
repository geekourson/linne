"""Linné B : identifier une séquence COI (ordre › famille › genre, taxonomie NCBI 2018) et auditer
une étiquette annoncée.

    python3 exemple.py                       # exemple intégré : Cuvierina pacifica, annoncée « Carabus »
    python3 exemple.py ACGT... Bombus        # votre séquence, et un genre annoncé (facultatif)

Depuis Python :

    from exemple import Linne
    m = Linne(pli=1)                         # pli 1 = le modèle de la démo
    print(m.identifier(sequence))
    print(m.auditer(sequence, "Carabus"))

Les fichiers (poids, classes, code) sont lus dans le dossier de ce script, ou téléchargés depuis
Hugging Face s'ils n'y sont pas.
"""
import json, math, os, sys

import torch
import torch.nn.functional as F

ICI = os.path.dirname(os.path.abspath(__file__))
DEPOT = "{ESPACE}/linne-b-50m"


def _fichier(nom):
    if os.path.exists(os.path.join(ICI, nom)):
        return os.path.join(ICI, nom)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(DEPOT, nom)


for _f in ("model.py", "modele_b.py", "vocab.py"):
    _fichier(_f)
sys.path.insert(0, os.path.dirname(_fichier("modele_b.py")))
from safetensors.torch import load_model     # noqa: E402
from model import ModelConfig                 # noqa: E402
from modele_b import ModeleB, RANGS_B         # noqa: E402
import vocab as V                             # noqa: E402

TABLE = V.table_octets()


class Linne:
    def __init__(self, pli=1, device="cpu"):
        c = json.load(open(_fichier(f"config_pli{pli}.json")))
        self.m = ModeleB(ModelConfig(**c["model_config"]), c["n_classes"], c["couche_taxons"], c["masquer"])
        load_model(self.m, _fichier(f"b_pli{pli}.safetensors"))
        self.m.eval().to(device)
        self.device = device
        cl = json.load(open(_fichier(f"classes_pli{pli}.json"), encoding="utf-8"))
        self.noms = {r: {e["index"]: e["nom"] for e in cl[r]} for r in RANGS_B}
        self.genres = {e["nom"]: e["index"] for e in cl["genus"]}

    def _entree(self, seq):
        s = "".join(seq.split()).upper()[:1020]
        ids = [V.STOI["<bos>"]] + TABLE[[ord(ch) if ord(ch) < 256 else ord("N") for ch in s]].tolist() + [V.STOI["<eos>"]]
        return torch.tensor([ids + [0, 0]], device=self.device), torch.tensor([len(ids)], device=self.device)

    @torch.no_grad()
    def identifier(self, seq):
        """Prédiction gloutonne ordre, puis famille sachant l'ordre, puis genre sachant la famille."""
        p = self.m.predire(*self._entree(seq))
        return {r: (self.noms[r].get(int(p[r][0]), "?"), round(float(p[f"p_{r}"][0]), 4)) for r in RANGS_B}

    @torch.no_grad()
    def auditer(self, seq, genre):
        """−log P(ordre, famille, genre annoncés | séquence) : le score de suspicion de C11.
        Repères mesurés sur 68 192 espèces d'insectes : médiane 0,37 ; 90 % sous 5,9 ; 99 % sous 10,3."""
        if genre not in self.genres:
            return {"genre": genre, "connu": False}
        g = self.genres[genre]
        f = int(self.m.parent_genre[g]); o = int(self.m.parent_famille[f]) if f else 0
        ids, lon = self._entree(seq)
        et = {"order": torch.tensor([o]), "family": torch.tensor([f]), "genus": torch.tensor([g])}
        tot, det = self.m.log_proba_chaine(ids, lon, {k: v.to(self.device) for k, v in et.items()})
        return {"genre": genre, "connu": True, "famille_2018": self.noms["family"].get(f, "?"),
                "ordre_2018": self.noms["order"].get(o, "?"), "score_suspicion": round(-float(tot[0]), 3),
                **{f"p_{r}": float(f"{math.exp(float(det[r][0])):.3g}") for r in RANGS_B}}


# Cuvierina pacifica (GenBank KP292735.1), un ptéropode (mollusque marin) que la taxonomie NCBI
# de 2018 rangeait dans le genre de carabes Carabus.
CUVIERINA = ("AACTTTATATTTAATTTTTGGGGTATGATGTGGAATAGTAGGGACAGGGTTGTCTTTATTAATTCGATTCGAACTAAGAGTCCCAGGGAC"
             "TCTTCTAGGGGATGGACATCTTTACAATGTAATTGTAACCGCCCACGCTTTTGTTATAATTTTTTTCTTAGTAATGCCTGTTTTAATTGG"
             "GGGATTTGGTAATTGAATGTTACCATTACTTATCGGGGCGCCGGATATGTCATTCCCACGAATGAATAATTTATCCTTCTGACTGCTTCC"
             "CCCTTCTTTTGTTTTTCTTTTATCTAGAGCTCTTGTTGAGTCAGGAGTCGGAACAGGATGAACTGTTTATCCTCCATTAAGAGGACCTAT"
             "TGCACACGCTGGTGGTGGTGTGGATTTAGCTATTTTTAGGCTTCATCTTGCCGGGGTTTCATCTATTTTAGGAGCTGTTAATTTTATAAC"
             "TACTGTTATTAATATACGAGCTCCTGGTATTAAGTGAGAACGGTTAAATTTATTCGTCTGATCAGTATTTTTAACTACTATTCTCCTTTT"
             "ATTATCACTTCCTGTACTAGCTGGAGCTATTACTATGTTACTTACAGATCGAAATTTTAATACAACCTTCTTTGATCCTACAGGAGGGGG"
             "TGATCCTATTTTATTTCAGCATTTATTC")

if __name__ == "__main__":
    seq = sys.argv[1] if len(sys.argv) > 1 else CUVIERINA
    genre = sys.argv[2] if len(sys.argv) > 2 else ("Carabus" if len(sys.argv) == 1 else None)
    m = Linne(pli=1)
    print("identification :", m.identifier(seq))
    if genre:
        print("audit          :", m.auditer(seq, genre))
