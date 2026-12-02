"""Compare deux dumps de taxonomie NCBI : quelles espèces d'un clade ont changé de genre / famille."""
import re, sys, json, collections

def load(d):
    parent, rank = {}, {}
    with open(f"{d}/nodes.dmp") as f:
        for l in f:
            p = l.split("\t|\t", 3)
            t = int(p[0]); parent[t] = int(p[1]); rank[t] = p[2]
    name = {}
    with open(f"{d}/names.dmp") as f:
        for l in f:
            p = l.rstrip("\t|\n").split("\t|\t")
            if p[3] == "scientific name":
                name[int(p[0])] = p[1]
    merged = {}
    with open(f"{d}/merged.dmp") as f:
        for l in f:
            p = l.rstrip("\t|\n").split("\t|\t")
            merged[int(p[0])] = int(p[1])
    return parent, rank, name, merged

def anc(t, parent, rank, want):
    out = {}
    while t in parent and t != 1:
        if rank[t] in want and rank[t] not in out:
            out[rank[t]] = t
        t = parent[t]
    return out

def lineage_has(t, parent, root):
    while t in parent and t != 1:
        if t == root: return True
        t = parent[t]
    return False

BINOM = re.compile(r"^[A-Z][a-z]+ [a-z]+$")
ROOT = int(sys.argv[3]) if len(sys.argv) > 3 else 50557  # Insecta
old = load(sys.argv[1]); new = load(sys.argv[2])
po, ro, no, _ = old; pn, rn, nn, mn = new
W = {"genus", "family", "order"}
moved = []; c = collections.Counter(); ex = collections.defaultdict(list)
for t, r in ro.items():
    if r != "species" or not BINOM.match(no.get(t, "")): continue
    if not lineage_has(t, po, ROOT): continue
    c["especes_2018"] += 1
    t2 = mn.get(t, t)
    if t2 not in pn: c["disparues"] += 1; continue
    if t2 != t: c["fusionnees"] += 1
    a, b = anc(t, po, ro, W), anc(t2, pn, rn, W)
    if "genus" not in a or "genus" not in b: c["sans_genre"] += 1; continue
    g_old, g_new = no[a["genus"]], nn[b["genus"]]
    if a["genus"] == b["genus"]:
        if g_old != g_new: c["genre_renomme_entier"] += 1
        continue
    # le genre (taxid) a changé
    kind = "vers_genre_existant_2018" if b["genus"] in po else "vers_genre_nouveau"
    c[kind] += 1
    fam_changed = a.get("family") != b.get("family")
    if fam_changed: c[kind + "+famille_changee"] += 1
    moved.append((t, t2, no[t], nn[t2], kind, fam_changed))
    if len(ex[kind]) < 12:
        ex[kind].append(f"{no[t]} -> {nn[t2]}  [{no.get(a.get('family'),'?')} -> {nn.get(b.get('family'),'?')}]")
print(json.dumps(c, indent=1, ensure_ascii=False))
for k, v in ex.items():
    print("\n#", k); print("\n".join(v))

json.dump(moved, open(sys.argv[4], "w"))
