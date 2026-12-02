"""C3 et C12 : perte exacte (bits par base) sur la totalité de val_vues et val_inedites.

Fenêtres consécutives de 1024 tokens qui couvrent tout le fichier (et non un échantillon
aléatoire, comme pendant l'entraînement).

    python3 mesurer_pertes.py --ckpt checkpoints/linne50m_r1_best.pt --out logs/eval/c3_pertes.json
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

import outils as O


@torch.no_grad()
def perte_fichier(m, chemin, T, lot=32, max_tokens=0):
    data = np.memmap(chemin, dtype=np.uint8, mode="r")
    n = len(data) if not max_tokens else min(len(data), max_tokens)
    dev = next(m.parameters()).device
    tot, cnt = 0.0, 0
    starts = list(range(0, n - 1, T))
    for i in range(0, len(starts), lot):
        xs, ys = [], []
        for s in starts[i:i + lot]:
            e = min(s + T, n - 1)
            x = np.zeros(T, np.int64); y = np.full(T, -1, np.int64)
            x[:e - s] = data[s:e]; y[:e - s] = data[s + 1:e + 1]
            xs.append(x); ys.append(y)
        x = torch.from_numpy(np.stack(xs)).to(dev); y = torch.from_numpy(np.stack(ys)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = m(x)
        l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                            ignore_index=-1, reduction="sum")
        tot += float(l); cnt += int((y >= 0).sum())
    return tot / cnt / math.log(2), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="data/prep")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    m, ck = O.charger(a.ckpt, O.appareil())
    res = dict(ckpt=a.ckpt, step=ck.get("step"), tokens_vus=ck.get("tokens_seen"),
               parametres_non_embedding=m.num_params())
    for k in ("val_vues", "val_inedites"):
        b, n = perte_fichier(m, os.path.join(a.data_dir, f"{k}.bin"), m.cfg.block_size, max_tokens=a.max_tokens)
        res[f"{k}_bits_par_base"] = b; res[f"{k}_tokens"] = n
        print(f"{k} : {b:.4f} bit/base sur {n:,} tokens", flush=True)
    res["ecart_bits"] = res["val_inedites_bits_par_base"] - res["val_vues_bits_par_base"]
    res["duree_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
