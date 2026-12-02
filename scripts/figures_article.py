"""Figures de l'article, tirées uniquement des journaux réels du dépôt (aucun recalcul de modèle,
sauf la figure 4, qui interroge le service de démo local sur deux exemples).

    python3 scripts/figures_article.py --sortie assets
"""
import argparse, csv, glob, json, math, os, urllib.request
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LN2 = math.log(2)
C = dict(b="#2563eb", k="#9ca3af", s="#f59e0b", v="#16a34a", r="#dc2626", t="#111827")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def courbes(sortie):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    # coût par token mesuré (JOURNAL, C12) : on trace en fonction du calcul, pas des tokens,
    # puisque C12 compare les tailles à calcul égal
    for nom, lab, col, fpt in (("linne30m_iso", "30 M", C["s"], 255.7e6), ("linne50m_r1", "50 M (retenu)", C["b"], 409.0e6),
                               ("linne75m_iso", "75 M", C["v"], 601.6e6)):
        x, vv, vi = [], [], []
        for r in csv.DictReader(open(f"logs/runs/{nom}_metrics.csv")):
            if r["loss_val"]:
                x.append(int(r["tokens_vus"]) * fpt / 1e15); vv.append(float(r["loss_val"]) / LN2)
                vi.append(float(r["loss_val_inedites"]) / LN2)
        ax[0].plot(x, vv, color=col, label=lab, lw=1.6); ax[1].plot(x, vi, color=col, label=lab, lw=1.6)
    ax[0].set_title("Espèces déjà vues (val_vues)"); ax[1].set_title("Espèces jamais vues (val_inedites)")
    for a in ax:
        a.set_xlabel("calcul dépensé (PétaFLOP)"); a.set_ylim(0.2, 0.6); a.grid(alpha=.25)
    ax[0].set_ylabel("perte (bit par base)")
    ax[1].axhspan(0.8, 1.4, color=C["r"], alpha=.08)
    ax[1].text(0.05, 0.585, "ma prédiction pour les inédites : 0,8 à 1,4 (hors cadre)", color=C["r"], fontsize=9)
    ax[1].legend(frameon=False)
    fig.suptitle("Trois tailles, même budget de calcul (C3, C12) — courbes sur 40 lots, chiffres finaux dans le texte", x=0.01, ha="left", fontweight="bold")
    fig.savefig(f"{sortie}/fig1_courbes.png"); plt.close(fig)


def ordre(sortie):
    pas, kl, p3, c4, c5 = [], [], [], [], []
    for f in sorted(glob.glob("logs/eval/instantanes/linne50m_r1_step*.json")):
        d = json.load(open(f)); g = d["genere"]
        pas.append(int(f.split("step")[1][:6])); kl.append(g["c6_kl_composition"])
        p3.append(g["c6_periodicite3_relative"]); c4.append(g["c4_taux_cadre_ouvert"]); c5.append(d["c5"]["rapport_genere"])
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    spec = [(ax[0, 0], kl, "KL de composition (seuil < 0,01)", 0.01, True),
            (ax[0, 1], p3, "rythme des codons, relatif au réel (seuil 0,8)", 0.8, False),
            (ax[1, 0], c4, "séquences sans codon stop (seuil 0,9)", 0.9, False),
            (ax[1, 1], c5, "rapport AGA+AGG insectes / vertébrés (seuil 5)", 5, True)]
    for a, y, t, s, log in spec:
        a.plot(pas, y, "o-", ms=3, color=C["b"]); a.axhline(s, color=C["r"], ls="--", lw=1)
        a.set_title(t, fontsize=10); a.grid(alpha=.25)
        if log: a.set_yscale("log")
    ax[1, 0].annotate("pas 1 000 : des suites de NNNN…\nqui n'ont jamais de stop", xy=(1000, c4[0]), xytext=(9000, 0.8),
                      arrowprops=dict(arrowstyle="->", color=C["t"]), fontsize=9)
    for a in ax[1]:
        a.set_xlabel("pas d'entraînement")
    fig.suptitle("L'ordre d'apprentissage (C6) : le code des vertébrés arrive avant la composition", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(f"{sortie}/fig2_ordre.png"); plt.close(fig)


def lift(sortie):
    e = json.load(open("logs/eval/c11_exploratoire.json"))
    ks = [100, 500, 1000, 2000, 5000, 10000]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(ks, [e["modeleB"][f"lift_top{k}"] for k in ks], "o-", color=C["b"], label="modèle B")
    ax.plot(ks, [e["kmer8"][f"lift_top{k}"] for k in ks], "o-", color=C["k"], label="8-mers (protocole pré-enregistré)")
    if os.path.exists("logs/eval/c11_kmer_symetrique.json"):
        s = json.load(open("logs/eval/c11_kmer_symetrique.json"))["kmer8_symetrique"]
        ax.plot(ks, [s[f"lift_top{k}"] for k in ks], "o--", color=C["s"], label="8-mers symétrique (exploratoire)")
    ax.axhline(1, color=C["t"], lw=.8); ax.axhline(3, color=C["r"], ls="--", lw=1)
    ax.text(110, 3.1, "ma prédiction : lift ≥ 3 au top 500", color=C["r"], fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("taille de la liste des espèces les plus suspectes")
    ax.set_ylabel("lift (× le hasard)"); ax.grid(alpha=.25); ax.legend(frameon=False)
    ax.set_title("Reclassements 2018 → 2026 retrouvés : un signal réel, mais faible (C11)", loc="left", fontweight="bold")
    fig.savefig(f"{sortie}/fig3_c11_lift.png"); plt.close(fig)


def surprise(sortie):
    ex = {e["id"]: e for e in json.load(open("demo/ressources/exemples.json"))}
    fig, ax = plt.subplots(2, 1, figsize=(11, 3.8), sharex=True)
    for a, k, t in ((ax[0], "insecte", "Bombus pensylvanicus, séquence intacte"),
                    (ax[1], "indels", "la même, abîmée : 5 % d'insertions et de délétions")):
        req = urllib.request.Request("http://127.0.0.1:8002/api/analyser", headers={"Content-Type": "application/json"},
                                     data=json.dumps(dict(sequence=ex[k]["sequence"])).encode())
        r = json.load(urllib.request.urlopen(req))["modele_a"]
        b = np.array(r["surprise_par_base"])
        a.imshow(b[None, :], aspect="auto", cmap="magma_r", vmin=0, vmax=4, interpolation="nearest")
        a.set_yticks([]); a.set_title(f"{t} : {str(round(r['perte_bits_par_base'], 2)).replace('.', ',')} bit/base, verdict « {r['verdict']} »",
                                      loc="left", fontsize=10)
    ax[1].set_xlabel("position dans la séquence (base)")
    fig.suptitle("La surprise du modèle, base par base (0 bit = clair, 4 bits = sombre)", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(f"{sortie}/fig4_surprise.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sortie", required=True); a = ap.parse_args()
    os.makedirs(a.sortie, exist_ok=True)
    for f in (courbes, ordre, lift, surprise):
        f(a.sortie); print(f"[figures] {f.__name__} ok", flush=True)
