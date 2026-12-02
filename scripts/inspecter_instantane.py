"""Exploratoire (C6) : à quoi ressemblent les séquences générées par un instantané précoce ?
    python3 scripts/inspecter_instantane.py checkpoints/linne50m_r1_step001000.pt 20"""
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import outils as O
dev = O.appareil(); m, ck = O.charger(sys.argv[1], dev); n = int(sys.argv[2])
gen = O.generer(m, [[O.encoder("")[0]]] * n, 1000, temperature=1.0, graine=1234)
for s in gen:
    c = collections.Counter(s[i:i+3] for i in range(0, len(s) - 2, 3))
    print(len(s), "cadres ouverts:", O.cadres_ouverts(s, O.STOPS_INV),
          "| codons distincts:", len(c), "| 3 plus fréquents:", c.most_common(3), "|", s[:90])
