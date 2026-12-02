"""Plus proches voisins sur GPU : baseline des 8-mers (CROYANCES.md) et embeddings du modèle A.

8-mers : chaque séquence devient son vecteur de comptes de 8-mers (4^8 = 65 536 dimensions,
les 8-mers contenant un code ambigu sont ignorés), normalisé en L2. La similarité est le
cosinus. Les références sont stockées en CSR par blocs. Le produit bloc CSR x requêtes
denses se fait sur la 3090, et on garde les k meilleurs voisins de chaque requête.

    from knn import Index8
    idx = Index8(sequences_reference, device)
    sims, voisins = idx.chercher(sequences_requetes, k=20)
"""
import numpy as np
import torch

K8 = 8
NK = 4 ** K8
_TAB = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate("ACGT"):
    _TAB[ord(_b)] = _i


def kmers8(seq):
    a = _TAB[np.frombuffer(seq.encode(), dtype=np.uint8)].astype(np.int64)
    if len(a) < K8:
        return np.zeros(0, dtype=np.int64)
    bad = (a == 255)
    a = np.where(bad, 0, a)
    code = np.zeros(len(a) - K8 + 1, dtype=np.int64)
    ok = np.ones(len(a) - K8 + 1, dtype=bool)
    for j in range(K8):
        code = code * 4 + a[j:len(a) - K8 + 1 + j]
        ok &= ~bad[j:len(a) - K8 + 1 + j]
    return code[ok]


def csr(seqs):
    indptr = [0]; cols = []; vals = []
    for s in seqs:
        u, c = np.unique(kmers8(s), return_counts=True)
        c = c.astype(np.float32)
        n = np.linalg.norm(c)
        cols.append(u); vals.append(c / n if n else c)
        indptr.append(indptr[-1] + len(u))
    return (np.asarray(indptr, dtype=np.int64),
            np.concatenate(cols) if cols else np.zeros(0, np.int64),
            np.concatenate(vals) if vals else np.zeros(0, np.float32))


class Index8:
    """Les blocs restent en RAM sous forme compacte (indices int32, poids float16 : 6 octets par
    k-mer distinct au lieu de 12), et ne sont assemblés en tenseur CSR float32 que sur le GPU, le
    temps du produit. Mesure à pleine échelle : ~1 G de k-mers distincts, soit ~6 Go au lieu de ~15."""

    def __init__(self, seqs, device, bloc=150_000):
        self.device = device
        self.blocs = []
        self.n = len(seqs)
        for d in range(0, len(seqs), bloc):
            ip, c, v = csr(seqs[d:d + bloc])
            self.blocs.append((d, torch.from_numpy(ip), torch.from_numpy(c.astype(np.int32)),
                               torch.from_numpy(v.astype(np.float16))))

    def _bloc_gpu(self, ip, c, v):
        return torch.sparse_csr_tensor(ip.to(self.device), c.to(self.device).long(), v.to(self.device).float(),
                                       size=(len(ip) - 1, NK))

    def _dense(self, seqs):
        Q = torch.zeros(NK, len(seqs), dtype=torch.float32)
        for j, s in enumerate(seqs):
            u, c = np.unique(kmers8(s), return_counts=True)
            c = c.astype(np.float32); n = np.linalg.norm(c)
            if n:
                Q[torch.from_numpy(u), j] = torch.from_numpy(c / n)
        return Q

    @torch.no_grad()
    def chercher(self, seqs, k=20, lot=2048):
        S_all, I_all = [], []
        for q0 in range(0, len(seqs), lot):
            Q = self._dense(seqs[q0:q0 + lot]).to(self.device)
            best_s = torch.full((Q.shape[1], k), -1.0, device=self.device)
            best_i = torch.full((Q.shape[1], k), -1, dtype=torch.long, device=self.device)
            for d, ip, c, v in self.blocs:
                Mg = self._bloc_gpu(ip, c, v)
                sim = (Mg @ Q).T                     # (requêtes, refs du bloc)
                kk = min(k, sim.shape[1])
                s, i = sim.topk(kk, dim=1)
                cat_s = torch.cat([best_s, s], 1); cat_i = torch.cat([best_i, i + d], 1)
                o = cat_s.topk(k, dim=1).indices
                best_s, best_i = cat_s.gather(1, o), cat_i.gather(1, o)
                del Mg, sim
            S_all.append(best_s.cpu()); I_all.append(best_i.cpu())
        return torch.cat(S_all), torch.cat(I_all)


class IndexDense:
    """Même interface, pour des embeddings denses déjà normalisés (modèle A)."""

    def __init__(self, E, device):
        self.E = E.to(device, dtype=torch.float16)
        self.device = device

    @torch.no_grad()
    def chercher(self, Q, k=20, lot=512):
        # lot de 512 : 512 x 1,33 M x 4 octets = 2,7 Go. Le lot de 4 096 d'origine demandait
        # 20 Go et a fait échouer la commande 0038 (D-012).
        S_all, I_all = [], []
        for q0 in range(0, len(Q), lot):
            q = Q[q0:q0 + lot].to(self.device, dtype=torch.float16)
            s, i = (q @ self.E.T).float().topk(k, dim=1)
            S_all.append(s.cpu()); I_all.append(i.cpu())
        return torch.cat(S_all), torch.cat(I_all)
