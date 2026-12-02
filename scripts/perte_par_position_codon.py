"""EXPLORATOIRE (ne compte pour aucune croyance) : la perte de A sur les espèces inédites se
concentre-t-elle sur la 3e position des codons ? Vérifie l'explication a posteriori de C3 (JOURNAL,
2026-11-25T00:52Z), restée jusqu'ici non mesurée.

On prend des séquences de val_inedites d'invertébrés ayant UN SEUL cadre de lecture ouvert (code des
invertébrés), on calcule la surprise de A base par base (CPU, fp32), et on la répartit par position
dans le codon. On mesure aussi, sur la 3e position, la part des positions « difficiles » (> 1 bit).

    python3 scripts/perte_par_position_codon.py --n 1000
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
import torch.nn.functional as F

import outils as O
from model import LinneGPT, ModelConfig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="logs/eval/exploratoire_perte_position_codon.json"); a = ap.parse_args()
    torch.set_num_threads(6)
    ck = torch.load("checkpoints/linne50m_r1_best.pt", map_location="cpu", weights_only=False)
    m = LinneGPT(ModelConfig(**ck["model_config"])); m.load_state_dict(ck["model"]); m.eval(); del ck
    rng = np.random.default_rng(1234)
    cand = [d for d in O.lire_meta("data/prep/sequences.tsv.gz", splits={"val_inedites"})
            if not d["vertebre"] and set(d["sequence"]) <= set("ACGT") and 500 <= len(d["sequence"]) <= 1020]
    rng.shuffle(cand)
    somme = np.zeros(3); n = np.zeros(3); dures = np.zeros(3); total = 0.0; pris = 0
    with torch.no_grad():
        for d in cand:
            s = d["sequence"]
            c = O.cadres_ouverts(s, O.STOPS_INV)
            if len(c) != 1:
                continue
            x = torch.tensor([O.encoder(s)])
            lg, _ = m(x)
            bits = (-F.log_softmax(lg[0, :-1].float(), -1).gather(-1, x[0, 1:, None])[:, 0] / math.log(2)).numpy()
            pos = (np.arange(len(s)) - c[0]) % 3        # 0, 1, 2 = 1re, 2e, 3e position du codon
            ok = np.arange(len(s)) >= 30                  # on ignore les 30 premières bases (pas encore de contexte)
            for p in range(3):
                sel = ok & (pos == p)
                somme[p] += bits[sel].sum(); n[p] += sel.sum(); dures[p] += (bits[sel] > 1).sum()
            total += bits[ok].sum(); pris += 1
            if pris >= a.n:
                break
    res = dict(n_sequences=pris,
               perte_moyenne_bits={f"position_{p+1}": round(float(somme[p] / n[p]), 4) for p in range(3)},
               part_de_la_perte_totale={f"position_{p+1}": round(float(somme[p] / total), 4) for p in range(3)},
               part_positions_sup_1_bit={f"position_{p+1}": round(float(dures[p] / n[p]), 4) for p in range(3)})
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
