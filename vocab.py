"""Le vocabulaire : une base = un token.

Il ne dépend d'aucune donnée, seulement de l'alphabet IUPAC des nucléotides. C'est
l'équivalent des 1968 coups UCI géométriquement possibles de Philidor : un ensemble
fini et connu d'avance, sans BPE (voir DECISIONS.md, D-005).

    A C G T        les quatre bases
    N              base inconnue
    R Y S W K M    ambiguïtés de deux bases (R = A ou G, Y = C ou T, ...)
    B D H V        ambiguïtés de trois bases

Tout autre caractère rencontré est ramené à N, et compté dans les statistiques.
"""
import json, sys

SPECIAUX = ["<pad>", "<bos>", "<eos>"]
BASES = list("ACGTN") + list("RYSWKM") + list("BDHV")
RESERVE = [f"<r{i}>" for i in range(24 - len(SPECIAUX) - len(BASES))]
ITOS = SPECIAUX + BASES + RESERVE
STOI = {t: i for i, t in enumerate(ITOS)}


def table_octets():
    """Table de correspondance octet ASCII -> id de token (inconnu -> N)."""
    import numpy as np
    t = np.full(256, STOI["N"], dtype=np.uint8)
    for b in BASES:
        t[ord(b)] = STOI[b]
        t[ord(b.lower())] = STOI[b]
    return t


def ecrire(chemin):
    v = dict(itos=ITOS, stoi=STOI, vocab_size=len(ITOS), pad_id=0, bos_id=1, eos_id=2)
    json.dump(v, open(chemin, "w"), indent=1)
    return v


if __name__ == "__main__":
    v = ecrire(sys.argv[1] if len(sys.argv) > 1 else "data/prep/vocab.json")
    print(f"{v['vocab_size']} tokens : {' '.join(ITOS)}")
