"""Service de démonstration de Linné (D-014) : une séquence COI en entrée, l'audit en sortie.

Même principe que le service de Curvy : bibliothèque standard seulement (http.server), écoute sur
la boucle locale, exposé par le Funnel Tailscale, CORS limité au blog, débit limité par adresse et
globalement. **Le service n'écrit rien sur disque** et ne journalise aucune séquence.

**CPU seulement.** La 3060 sert la production (Curvy…) et la 3090 est la carte d'entraînement :
la démo ne prend aucune des deux. Une analyse complète coûte environ 0,7 s sur 4 cœurs.

Ce que renvoie /api/analyser, pour une séquence :
  - modèle A : perte en bit par base, et la « surprise » base par base, comparées à de vrais COI
    inédits et à des COI abîmés (calibration.json) → « je ne sais pas » (C9)
  - modèle B (b_pli1) : ordre, famille, genre, chacun avec ses 5 meilleures hypothèses
  - si un genre est annoncé : la probabilité que B donne à cette étiquette, et son rang parmi les
    68 673 espèces d'insectes de C11 → « étiquette suspecte » (C10, C11)
  - la méthode simple, pour comparaison honnête : les 5 plus proches voisins 8-mers

    python3 demo/serveur.py --port 8002 --origine https://www.billygirboux.fr --proxy-de-confiance 127.0.0.1
"""
import argparse, json, math, os, re, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # jamais de GPU (voir plus haut)

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

import outils as O
import vocab as V
from knn import kmers8, NK
from modele_b import RANGS_B

RES = os.path.join(RACINE, "demo", "ressources")
MAX_BASES = 1020
MIN_BASES = 100
IUPAC = set("ACGTNRYSWKMBDHV")
NOMS_RANGS = {"order": "ordre", "family": "famille", "genus": "genre"}


# ---------------------------------------------------------------------------
# Limitation de débit : seau à jetons par adresse et global (comme Curvy)
# ---------------------------------------------------------------------------
class Seau:
    def __init__(self, capacite, par_s):
        self.capacite, self.par_s, self.jetons, self.dernier = capacite, par_s, float(capacite), None

    def consommer(self, t, cout):
        if self.dernier is not None:
            self.jetons = min(self.capacite, self.jetons + (t - self.dernier) * self.par_s)
        self.dernier = t
        if self.jetons >= cout:
            self.jetons -= cout
            return 0.0
        return (cout - self.jetons) / self.par_s


class Limiteur:
    def __init__(self, par_adresse=(6, 0.3), global_=(20, 1.2), max_adresses=4096, oubli_s=900):
        self.pa, self.max, self.oubli = par_adresse, max_adresses, oubli_s
        self.glob = Seau(*global_)
        self.seaux = {}
        self.verrou = threading.Lock()

    def verifier(self, adresse, t, cout):
        with self.verrou:
            if len(self.seaux) > self.max:
                self.seaux = {a: s for a, s in self.seaux.items() if t - (s.dernier or t) < self.oubli}
                if len(self.seaux) > self.max:
                    self.seaux.clear()
            s = self.seaux.setdefault(adresse, Seau(*self.pa))
            attente = s.consommer(t, cout)
            if attente > 0:
                return attente
            attente = self.glob.consommer(t, cout)
            if attente > 0:
                s.jetons += cout        # le refus global ne doit pas coûter au client
            return attente


# ---------------------------------------------------------------------------
# Modèles et ressources
# ---------------------------------------------------------------------------
class Etat:
    mA = mB = None
    noms = genres = calib = exemples = None
    index = index_esp = index_genre = noms_index = None
    verrou = threading.Lock()       # une inférence à la fois : le CPU est partagé
    limiteur = None
    origine = None
    proxys = set()
    genres_tries = None


def charger(ckpt_a, ckpt_b, fils):
    torch.set_num_threads(fils)
    t0 = time.time()
    ck = torch.load(ckpt_a, map_location="cpu", weights_only=False)
    from model import LinneGPT, ModelConfig
    Etat.mA = LinneGPT(ModelConfig(**ck["model_config"])); Etat.mA.load_state_dict(ck["model"]); Etat.mA.eval()
    del ck
    Etat.mB, _, ckb = O.charger_b(ckpt_b, "cpu")
    assert ckb["exclure_pli"] == 1 and ckb["masquer"] and ckb["couche_taxons"] == 12
    n = json.load(open(os.path.join(RES, "noms.json")))
    Etat.noms = {r: {int(i): v for i, v in d.items()} for r, d in n["classes"].items()}
    Etat.genres = n["genres"]
    Etat.genres_tries = sorted(Etat.genres, key=str.lower)
    Etat.calib = json.load(open(os.path.join(RES, "calibration.json")))
    Etat.exemples = json.load(open(os.path.join(RES, "exemples.json")))
    z = np.load(os.path.join(RES, "index8.npz"))
    Etat.index = sp.csr_matrix((z["vals"].astype(np.float32), z["cols"].astype(np.int32), z["indptr"]),
                               shape=(len(z["indptr"]) - 1, NK))
    Etat.index_esp, Etat.index_genre = z["espece"], z["genre"]
    Etat.noms_index = {int(k): v for k, v in json.load(open(os.path.join(RES, "noms_index8.json"))).items()}
    print(f"[linne-demo] prêt en {time.time()-t0:.0f} s : index 8-mers {Etat.index.shape[0]:,} espèces, "
          f"{len(Etat.genres):,} genres", flush=True)


def centile(q, x):
    """Fraction (0..1) de la distribution calibrée (201 quantiles) qui est <= x."""
    return float(np.interp(x, q, np.linspace(0, 1, len(q)), left=0.0, right=1.0))


def nettoyer(brut):
    lignes = [l for l in brut.replace("\r", "").split("\n") if not l.lstrip().startswith(">")]
    s = re.sub(r"[\s\d\-\.]", "", "".join(lignes)).upper().replace("U", "T")
    bad = sorted(set(s) - IUPAC)
    if bad:
        raise ValueError(f"caractères non reconnus : {''.join(bad[:10])} (attendu : A, C, G, T et codes IUPAC)")
    if len(s) < MIN_BASES:
        raise ValueError(f"séquence trop courte ({len(s)} bases, minimum {MIN_BASES})")
    if len(s) > 5000:
        raise ValueError(f"séquence trop longue ({len(s)} bases) : collez un code-barre COI (~650 bases)")
    tronque = len(s) > MAX_BASES
    return s[:MAX_BASES], tronque, len(s)


@torch.no_grad()
def analyse_a(seq):
    m = Etat.mA
    x = torch.tensor([O.encoder(seq)])
    logits, _ = m(x)
    lp = F.log_softmax(logits[0, :-1].float(), -1).gather(-1, x[0, 1:, None])[:, 0]
    bits = (-lp / math.log(2)).numpy()
    perte = float(bits.mean())
    c = Etat.calib
    p_reel = 1 - centile(c["perte_a_reel"], perte)          # part des vrais COI encore plus surprenants
    if p_reel >= 0.05:
        verdict, texte = "vraisemblable", "ressemble à un vrai COI d'animal"
    elif p_reel >= 0.005:
        verdict, texte = "douteuse", "inhabituelle : séquence abîmée, contaminée, ou d'un groupe rare"
    else:
        verdict, texte = "anormale", "le modèle ne reconnaît pas un COI intact : « je ne sais pas »"
    cadres_inv = O.cadres_ouverts(seq, O.STOPS_INV)
    cadres_vert = O.cadres_ouverts(seq, O.STOPS_VERT)
    return dict(perte_bits_par_base=round(perte, 4), part_vrais_coi_plus_surprenants=round(p_reel, 4),
                verdict=verdict, texte=texte,
                reperes=dict(vrais_coi_mediane=round(c["perte_a_reel"][100], 3),
                             abimes_5pc_indels_mediane=round(c["perte_a_indels"][100], 3),
                             aleatoire_mediane=round(c["perte_a_aleatoire"][100], 3)),
                surprise_par_base=[round(float(b), 2) for b in bits],
                cadres_ouverts=dict(invertebres=cadres_inv, vertebres=cadres_vert))


@torch.no_grad()
def _logits_b(h_bas, p_eos, ordre, famille):
    """Couches 12 à 15 seulement : les 12 premières ne dépendent pas des taxons (D-012), on les calcule une fois."""
    mb = Etat.mB; m = mb.tronc
    x = h_bas.clone()
    T = x.shape[1]
    cos, sin = m.rope_cos[:T], m.rope_sin[:T]
    x[0, p_eos + 1] = mb.emb_ordre(ordre)[0]
    x[0, p_eos + 2] = mb.emb_famille(famille)[0]
    for b in m.blocks[mb.couche_taxons:]:
        x = b(x, cos, sin)
    h = m.norm_final(x)
    et = {"order": ordre, "family": famille, "genus": torch.zeros_like(ordre)}
    return {r: mb._masque(r, mb.tetes[r](h[:, p_eos + k]).float(), et) for k, r in enumerate(RANGS_B)}


def _top(r, lg, k=5):
    p = F.softmax(lg[0], -1)
    v, i = p.topk(k)
    return [dict(nom=Etat.noms[r].get(int(j), "?"), p=round(float(x), 4)) for x, j in zip(v, i) if float(x) > 1e-4]


def _p(lp):
    """Probabilité à 3 chiffres significatifs : 2e-11 doit rester 2e-11, pas devenir 0."""
    return float(f"{math.exp(float(lp)):.3g}")


@torch.no_grad()
def analyse_b(seq, genre_annonce):
    mb = Etat.mB; m = mb.tronc
    enc = O.encoder(seq) + [V.STOI["<eos>"]]
    ids = torch.tensor([enc + [0, 0]])
    p_eos = len(enc) - 1
    T = ids.shape[1]
    cos, sin = m.rope_cos[:T], m.rope_sin[:T]
    x = m.tok_emb(ids)
    for b in m.blocks[:mb.couche_taxons]:
        x = b(x, cos, sin)
    z = torch.zeros(1, dtype=torch.long)
    lg = _logits_b(x, p_eos, z, z)
    o = lg["order"].argmax(-1)
    lg_f = _logits_b(x, p_eos, o, z)
    f = lg_f["family"].argmax(-1)
    lg_g = _logits_b(x, p_eos, o, f)
    g = lg_g["genus"].argmax(-1)
    p = [float(F.softmax(l[0], -1)[int(c)]) for l, c in ((lg["order"], o), (lg_f["family"], f), (lg_g["genus"], g))]
    pred = dict(ordre=Etat.noms["order"].get(int(o), "?"), famille=Etat.noms["family"].get(int(f), "?"),
                genre=Etat.noms["genus"].get(int(g), "?"), p_ordre=round(p[0], 4), p_famille=round(p[1], 4),
                p_genre=round(p[2], 4), confiance_chaine=round(p[0] * p[1] * p[2], 4),
                top_ordres=_top("order", lg["order"]), top_familles=_top("family", lg_f["family"]),
                top_genres=_top("genus", lg_g["genus"]))
    audit = None
    if genre_annonce:
        gi = Etat.genres.get(genre_annonce)
        if gi is None:
            audit = dict(genre_annonce=genre_annonce, connu=False,
                         texte="genre inconnu du modèle : absent de la taxonomie 2018 apprise par B")
        else:
            oa, fa = torch.tensor([gi["o"]]), torch.tensor([gi["f"]])
            lp_o = F.log_softmax(lg["order"][0], -1)[gi["o"]] if gi["o"] else torch.tensor(0.)
            l2 = _logits_b(x, p_eos, oa, fa) if gi["f"] else None
            # la famille est prédite en p_eos+1, qui ne voit pas encore l'embedding de famille (causal) :
            # les logits de famille de l2 sont donc exactement ceux « sachant l'ordre »
            lp_f = F.log_softmax(l2["family"][0], -1)[gi["f"]] if l2 is not None else torch.tensor(0.)
            lp_g = F.log_softmax(l2["genus"][0], -1)[gi["g"]] if l2 is not None else torch.tensor(0.)
            score = -float(lp_o + lp_f + lp_g)
            rang = 1 - centile(Etat.calib["score_b_c11"], score)
            audit = dict(genre_annonce=genre_annonce, connu=True,
                         lignee_2018=dict(phylum=gi["phylum"], classe=gi["classe"], ordre=gi["ordre"], famille=gi["famille"]),
                         p_ordre=_p(lp_o), p_famille=_p(lp_f), p_genre=_p(lp_g), score_suspicion=round(score, 3),
                         part_especes_c11_plus_suspectes=round(rang, 5),
                         texte=("étiquette très suspecte" if rang < 0.01 else "étiquette à vérifier" if rang < 0.1
                                else "étiquette cohérente avec la séquence"))
    return pred, audit


def analyse_8mers(seq, k=5):
    u, c = np.unique(kmers8(seq), return_counts=True)
    if not len(u):
        return []
    q = np.zeros(NK, np.float32); q[u] = c / np.linalg.norm(c)
    sim = Etat.index @ q
    top = np.argpartition(-sim, k)[:k]
    top = top[np.argsort(-sim[top])]
    return [dict(espece=Etat.noms_index.get(int(Etat.index_esp[i]), "?"),
                 genre=Etat.noms_index.get(int(Etat.index_genre[i]), "?"), similarite=round(float(sim[i]), 4))
            for i in top]


def analyser(charge):
    seq, tronque, n = nettoyer(str(charge.get("sequence", "")))
    genre = str(charge.get("genre_annonce", "") or "").strip()[:80]
    genre = genre[:1].upper() + genre[1:].lower() if genre else ""
    t0 = time.time()
    with Etat.verrou:
        a = analyse_a(seq)
        pred, audit = analyse_b(seq, genre)
        knn = analyse_8mers(seq)
    # B répond toujours, même sur de l'ADN aléatoire : c'est A qui dit si la réponse a un sens (C9)
    pred["avertissement"] = (None if a["verdict"] == "vraisemblable" else
                             "A ne reconnaît pas un COI intact : l'identification de B n'est pas fiable"
                             if a["verdict"] == "anormale" else
                             "séquence inhabituelle pour A : prudence sur l'identification")
    return dict(sequence=dict(longueur=len(seq), longueur_recue=n, tronquee=tronque,
                              part_ambigue=round(sum(ch not in "ACGT" for ch in seq) / len(seq), 4)),
                modele_a=a, modele_b=pred, audit=audit, plus_proches_voisins_8mers=knn,
                duree_ms=int((time.time() - t0) * 1000))


INFO = dict(
    nom="Linné", version="démo 1 (D-014)",
    modele_a="Transformer décodeur, 51,4 M de paramètres, entraîné de zéro sur 1,15 G bases de COI publiés avant le 2018-12-01",
    modele_b="b_pli1 : le tronc de A + têtes ordre/famille/genre (recette D-013). Il n'a jamais vu 20 % des espèces "
             "d'insectes (le pli 1 de C11), dont Cuvierina pacifica et C. cancapae.",
    methode_simple="plus proche voisin par 8-mers, sur une séquence par espèce, sans les espèces du pli 1",
    taxonomie="NCBI au 2018-12-01 : le modèle ne connaît que les noms et classements de cette date",
    limites="identification au genre : la méthode simple fait mieux en moyenne (97 % contre ≈ 90 % sur des espèces "
            "connues) ; le score de suspicion n'a qu'un pouvoir faible sur les reclassements 2018 → 2026 (C11)")


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Gestionnaire(BaseHTTPRequestHandler):
    server_version = "linne-demo"
    COUTS = {"/api/analyser": 1.0}

    def _chemin(self):
        p = self.path.split("?", 1)[0]
        return p[len("/linne"):] if p.startswith("/linne/") else p   # monté sous /linne par le Funnel ou non

    def _adresse(self):
        directe = self.client_address[0] if self.client_address else "inconnu"
        if directe not in Etat.proxys:
            return directe
        m = [x.strip() for x in self.headers.get("X-Forwarded-For", "").split(",") if x.strip()]
        return m[-1] if m else directe

    def _debit_ok(self, cout):
        attente = Etat.limiteur.verifier(self._adresse(), time.monotonic(), cout)
        if attente <= 0:
            return True
        s = max(1, int(attente + 0.999))
        self._json(429, dict(erreur="trop de requêtes : le service est partagé", reessayer_dans_s=s),
                   {"Retry-After": str(s)})
        return False

    def _cors(self):
        if Etat.origine:
            self.send_header("Access-Control-Allow-Origin", Etat.origine)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "86400")

    def _json(self, code, charge, entetes=None):
        corps = json.dumps(charge, ensure_ascii=False).encode()
        self.send_response(code)
        self._cors()
        for k, v in (entetes or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if not self._debit_ok(0.1):
            return
        p = self._chemin()
        if p == "/api/sante":
            return self._json(200, dict(ok=True, **INFO))
        if p == "/api/exemples":
            return self._json(200, dict(exemples=Etat.exemples))
        if p == "/api/genres":
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query).get("q", [""])[0].strip().lower()[:40]
            res = [g for g in Etat.genres_tries if g.lower().startswith(q)][:12] if len(q) >= 2 else []
            return self._json(200, dict(genres=[dict(nom=g, famille=Etat.genres[g]["famille"],
                                                     ordre=Etat.genres[g]["ordre"]) for g in res]))
        self._json(404, dict(erreur="introuvable"))

    def do_POST(self):
        if self._chemin() != "/api/analyser":
            return self._json(404, dict(erreur="introuvable"))
        if not self._debit_ok(1.0):
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if n <= 0 or n > 20_000:
            return self._json(413 if n > 0 else 400, dict(erreur="corps absent ou trop gros (20 Ko maximum)"))
        try:
            charge = json.loads(self.rfile.read(n))
            if not isinstance(charge, dict):
                raise ValueError("objet JSON attendu")
            return self._json(200, analyser(charge))
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, dict(erreur=str(e)))
        except Exception as e:  # noqa: BLE001
            print(f"[linne-demo] erreur interne : {type(e).__name__}: {e}", flush=True)
            return self._json(500, dict(erreur="erreur interne"))

    def log_message(self, fmt, *args):
        # une ligne par requête, sans corps ni séquence : les visiteurs n'ont pas à être tracés
        print(f"[linne-demo] {self.command} {self._chemin()} {args[1] if len(args) > 1 else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--ckpt-a", default=os.path.join(RACINE, "checkpoints/linne50m_r1_best.pt"))
    ap.add_argument("--ckpt-b", default=os.path.join(RACINE, "checkpoints/b_pli1.pt"))
    ap.add_argument("--fils", type=int, default=4)
    ap.add_argument("--origine", default="")
    ap.add_argument("--proxy-de-confiance", nargs="*", default=[])
    a = ap.parse_args()
    Etat.origine = a.origine or None
    Etat.proxys = set(a.proxy_de_confiance)
    Etat.limiteur = Limiteur()
    charger(a.ckpt_a, a.ckpt_b, a.fils)
    srv = ThreadingHTTPServer((a.host, a.port), Gestionnaire)
    srv.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=srv.shutdown).start())
    print(f"[linne-demo] écoute sur http://{a.host}:{a.port}/ (origine CORS : {Etat.origine})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
