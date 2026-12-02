"""Prépare la publication Hugging Face des poids de Linné (aucun envoi : ce script n'écrit qu'en local).

Deux dépôts :

  1. `linne-50m` : le modèle A (génératif, sans étiquette), converti en `LlamaForCausalLM`.
     L'architecture reprise de Philidor (pre-norm, RMSNorm, RoPE, SwiGLU, embeddings liés) est
     exactement celle de Llama : la conversion de Philidor s'applique telle quelle, et l'on
     vérifie que les deux implémentations donnent les mêmes logits. Le tokenizer est au niveau
     de la lettre : une base = un token, <bos> ajouté en tête, minuscules acceptées, tout
     caractère inconnu ramené à N (exactement comme `vocab.table_octets` à l'entraînement).

  2. `linne-b-50m` : les 5 modèles B de C11 (b_pli0 à b_pli4, recette D-013). B n'est pas une
     architecture standard (têtes ordre/famille/genre, softmax hiérarchique, injection des
     taxons à la couche 12) : on publie les poids en safetensors avec le code PyTorch nécessaire,
     les classes (index → taxid NCBI 2018 → nom) et un exemple. On vérifie que les poids relus
     depuis les safetensors redonnent exactement les logits du checkpoint d'origine.

    python3 scripts/convertir_hf.py --out hf --espace billygeekourson
"""
import argparse, json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from safetensors.torch import save_model, load_model

import vocab as V
import outils as O
import preparer as P
from model import LinneGPT, ModelConfig
from modele_b import ModeleB, RANGS_B

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARTES = os.path.join(RACINE, "scripts", "cartes_hf")


def etat_llama(src, cfg):
    d = cfg.n_embd; out = {"model.embed_tokens.weight": src["tok_emb.weight"]}
    for i in range(cfg.n_layer):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        wq, wk, wv = src[p + "attn.qkv.weight"].split(d, dim=0)
        out[q + "self_attn.q_proj.weight"] = wq; out[q + "self_attn.k_proj.weight"] = wk
        out[q + "self_attn.v_proj.weight"] = wv; out[q + "self_attn.o_proj.weight"] = src[p + "attn.proj.weight"]
        out[q + "mlp.gate_proj.weight"] = src[p + "mlp.gate.weight"]
        out[q + "mlp.up_proj.weight"] = src[p + "mlp.up.weight"]
        out[q + "mlp.down_proj.weight"] = src[p + "mlp.down.weight"]
        out[q + "input_layernorm.weight"] = src[p + "norm_attn.weight"]
        out[q + "post_attention_layernorm.weight"] = src[p + "norm_mlp.weight"]
    out["model.norm.weight"] = src["norm_final.weight"]
    if not cfg.tie_embeddings:
        out["lm_head.weight"] = src["lm_head.weight"]
    return out


def tokenizer(out_dir, block_size):
    from tokenizers import Tokenizer, Regex, models, normalizers, pre_tokenizers, decoders, processors
    stoi = dict(V.STOI)
    tok = Tokenizer(models.WordLevel(vocab=stoi, unk_token="N"))
    tok.normalizer = normalizers.Sequence(
        [normalizers.Replace(Regex(r"\s"), "")] + [normalizers.Replace(c.lower(), c) for c in V.BASES])
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tok.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", stoi["<bos>"])])
    tok.decoder = decoders.Fuse()
    tok.save(os.path.join(out_dir, "tokenizer.json"))
    json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": block_size,
               "bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>",
               "clean_up_tokenization_spaces": False}, open(os.path.join(out_dir, "tokenizer_config.json"), "w"), indent=2)
    # N n'est PAS déclaré comme jeton spécial : c'est une vraie base (inconnue), qui doit survivre
    # au décodage ; le repli des caractères inconnus vers N est porté par le modèle WordLevel.
    json.dump({"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>"},
              open(os.path.join(out_dir, "special_tokens_map.json"), "w"), indent=2)


def modele_a(a):
    from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
    out = os.path.join(a.out, "linne-50m"); os.makedirs(out, exist_ok=True)
    ck = torch.load(a.ckpt_a, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["model_config"])
    hf_cfg = LlamaConfig(vocab_size=cfg.vocab_size, hidden_size=cfg.n_embd, intermediate_size=cfg.mlp_hidden,
                         num_hidden_layers=cfg.n_layer, num_attention_heads=cfg.n_head, num_key_value_heads=cfg.n_head,
                         max_position_embeddings=cfg.block_size, rms_norm_eps=1e-6, rope_theta=cfg.rope_theta,
                         tie_word_embeddings=cfg.tie_embeddings, attention_bias=False, mlp_bias=False,
                         hidden_act="silu", bos_token_id=1, eos_token_id=2, pad_token_id=0)
    hf = LlamaForCausalLM(hf_cfg)
    manque, inattendu = hf.load_state_dict(etat_llama(ck["model"], cfg), strict=False)
    assert not inattendu, inattendu
    assert all("lm_head" in m for m in manque), manque
    hf.tie_weights(); hf.eval()
    nous = LinneGPT(cfg); nous.load_state_dict(ck["model"]); nous.eval()
    torch.manual_seed(0); err = 0.0
    with torch.no_grad():
        for T in (1, 7, 64, 658, cfg.block_size):
            x = torch.randint(0, cfg.vocab_size, (2, T))
            e = (nous(x)[0] - hf(x).logits).abs().max().item(); err = max(err, e)
            print(f"[A] longueur {T:>4} : écart max sur les logits {e:.2e}", flush=True)
    if err > 1e-4:
        raise SystemExit(f"[A] ÉCHEC : écart {err:.2e}, ne pas publier")
    hf.save_pretrained(out, safe_serialization=True)
    tokenizer(out, cfg.block_size)
    shutil.copy(os.path.join(RACINE, "data/prep/vocab.json"), os.path.join(out, "vocab.json"))
    # le tokenizer doit encoder exactement comme l'entraînement
    tk = AutoTokenizer.from_pretrained(out)
    rng = np.random.default_rng(0)
    essais = ["ACGT", "acgtNNRY", "ACGT\nAC GT", "ACGTXZ-"] + ["".join(rng.choice(list("ACGTNRYSWKMBDHV"), 700)) for _ in range(20)]
    for s in essais:
        attendu = O.encoder(re.sub(r"\s", "", s))
        assert tk(s)["input_ids"] == attendu, (s[:20], tk(s)["input_ids"][:10], attendu[:10])
    for s in ("ACGTN", "ACGTNRYKMSWBDHV"):
        assert tk.decode(O.encoder(s), skip_special_tokens=True) == s, tk.decode(O.encoder(s), skip_special_tokens=True)
    print(f"[A] tokenizer identique à l'encodage d'entraînement sur {len(essais)} essais ; écart logits max {err:.2e}", flush=True)
    return err


def modele_b(a):
    out = os.path.join(a.out, "linne-b-50m"); os.makedirs(out, exist_ok=True)
    _, _, nom = P.charger_taxo(P.TAXO_2018)
    rng = np.random.default_rng(0)
    ids = torch.tensor([O.encoder("".join(rng.choice(list("ACGT"), 650))) + [V.STOI["<eos>"], 0, 0]])
    lon = torch.tensor([652])
    for k in range(5):
        ck = torch.load(os.path.join(RACINE, f"checkpoints/b_pli{k}.pt"), map_location="cpu", weights_only=False)
        assert ck["exclure_pli"] == k
        c = dict(model_config=ck["model_config"], n_classes=ck["n_classes"], couche_taxons=ck["couche_taxons"],
                 masquer=ck["masquer"], exclure_pli=k, pas=ck["pas"],
                 recette={x: ck["recette"][x] for x in ("lot", "lr", "geler", "mult_lr_taxons", "plafond",
                                                         "masquer", "prototypes", "echelle_proto", "pas")})
        # chaque pli a ses propres classes : un genre dont toutes les espèces sont dans le pli k est inconnu de B_k
        classes = {r: sorted(((int(i), int(t)) for t, i in ck["classes"][r].items())) for r in RANGS_B}
        json.dump(c, open(os.path.join(out, f"config_pli{k}.json"), "w"), indent=1)
        json.dump({r: [dict(index=i, taxid=t, nom=nom.get(t, "")) for i, t in classes[r]] for r in RANGS_B},
                  open(os.path.join(out, f"classes_pli{k}.json"), "w"), ensure_ascii=False)
        # vérification : relu depuis safetensors == checkpoint d'origine
        cfg = ModelConfig(**c["model_config"])
        m1 = ModeleB(cfg, c["n_classes"], c["couche_taxons"], c["masquer"]); m1.load_state_dict(ck["modele"]); m1.eval()
        # save_model gère les poids liés (lm_head = tok_emb) en n'écrivant qu'une copie
        save_model(m1, os.path.join(out, f"b_pli{k}.safetensors"), metadata={"exclure_pli": str(k)})
        m2 = ModeleB(cfg, c["n_classes"], c["couche_taxons"], c["masquer"])
        load_model(m2, os.path.join(out, f"b_pli{k}.safetensors")); m2.eval()
        assert m2.tronc.lm_head.weight.data_ptr() == m2.tronc.tok_emb.weight.data_ptr(), "liaison perdue"
        p1, p2 = m1.predire(ids, lon), m2.predire(ids, lon)
        e = max((p1[f"p_{r}"] - p2[f"p_{r}"]).abs().max().item() for r in RANGS_B)
        assert e == 0.0 and all(int(p1[r]) == int(p2[r]) for r in RANGS_B), f"pli {k} : écart {e}"
        print(f"[B] pli {k} : écrit et relu à l'identique ; classes " +
              ", ".join(f"{r} {len(classes[r])}" for r in RANGS_B), flush=True)
    for f in ("model.py", "modele_b.py", "vocab.py"):
        shutil.copy(os.path.join(RACINE, f), os.path.join(out, f))
    ex = open(os.path.join(CARTES, "exemple_b.py")).read().replace("{ESPACE}", a.espace)
    open(os.path.join(out, "exemple.py"), "w").write(ex)


def cartes(a):
    for nomrep in ("linne-50m", "linne-b-50m"):
        s = (open(os.path.join(CARTES, f"{nomrep}.md")).read().replace("{ESPACE}", a.espace)
             .replace("{URL_A}", f"https://huggingface.co/{a.espace}/linne-50m")
             .replace("{URL_B}", f"https://huggingface.co/{a.espace}/linne-b-50m"))
        open(os.path.join(a.out, nomrep, "README.md"), "w").write(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--espace", default="billygeekourson")
    ap.add_argument("--ckpt-a", default=os.path.join(RACINE, "checkpoints/linne50m_r1_best.pt"))
    a = ap.parse_args()
    torch.set_num_threads(8)
    modele_a(a); modele_b(a); cartes(a)
    for d in ("linne-50m", "linne-b-50m"):
        print(f"\n{a.out}/{d}/")
        for f in sorted(os.listdir(os.path.join(a.out, d))):
            print(f"  {f:<30} {os.path.getsize(os.path.join(a.out, d, f))/1e6:9.2f} Mo")


if __name__ == "__main__":
    main()
