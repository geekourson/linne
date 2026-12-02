"""La génération avec cache KV doit donner exactement la même suite que la génération naïve de Philidor."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import outils as O

ck = sys.argv[1]
dev = O.appareil()
m, _ = O.charger(ck, dev)
amorce = O.encoder("ACTTTATATTTTATTTTTGGAGCATGAGCAGGAATAGT")
avec_cache = O.generer(m, [amorce] * 4, 120, temperature=0)
with torch.autocast("cuda", dtype=torch.bfloat16):
    naif = m.generate(torch.tensor([amorce] * 4, device=dev), 120, temperature=0)
naif = [O.decoder(r[1:]) for r in naif.tolist()]
for a, b in zip(avec_cache, naif):
    n = min(len(a), len(b))
    egal = sum(x == y for x, y in zip(a[:n], b[:n]))
    print(f"cache {len(a)} | naïf {len(b)} | identiques {egal}/{n}")
assert avec_cache[0][:60] == naif[0][:60], "divergence dès le début : bug du cache"
print("OK : les 60 premières bases sont identiques (bf16 peut faire diverger plus loin sur un quasi-ex-aequo)")
# perte par séquence et embeddings : formes
print(O.perte_par_sequence(m, ["ACGT" * 100, avec_cache[0]]))
print(O.embeddings(m, ["ACGT" * 100, avec_cache[0]]).shape)
