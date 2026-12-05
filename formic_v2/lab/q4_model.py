"""Formic V2 — chargeur du professeur Qwen4-35B-A3B (BF16) et utilitaires de poids.
Dérivé de formic_inkling/lab/ink_model.py (load_teacher) ; le correctif NVFP4 d'Inkling n'a pas d'objet ici (BF16 publié).

Points propres à Qwen4 :
  * l'architecture est native dans Transformers 5.26.0 (models/qwen4_moe) : aucun code de modèle distant n'est exécuté ;
  * le tokeniseur officiel (tokenization_qwen4.py + encoding_qwen4.py du dépôt du modèle, lus avant exécution) est importé
    directement par son chemin, sans `trust_remote_code` : le chargeur de modules dynamiques de Transformers exige le paquet
    `xgrammar` (import paresseux dans `init_xgrammar`, inutile ici), que l'on n'installe pas ;
  * la table PLE (20,48 Mds de poids, 40,96 Go) reste en RAM de l'hôte (`_no_placement_params`), le reste va sur le GPU ;
  * le bloc `mtp.*` du checkpoint est ignoré par Transformers (`_keys_to_ignore_on_load_unexpected`).
"""
import os, sys, time, types, json, struct, torch
MODEL_DIR = os.environ.get("Q4_MODEL_DIR", "/workspace/models/qwen4-35b-a3b")
_IDX = {}


def load_tokenizer():
    if "qwen4_remote" not in sys.modules:
        pkg = types.ModuleType("qwen4_remote"); pkg.__path__ = [MODEL_DIR]; sys.modules["qwen4_remote"] = pkg
    import qwen4_remote.tokenization_qwen4 as tq
    cfg = json.load(open(os.path.join(MODEL_DIR, "tokenizer_config.json")))
    kw = {k: v for k, v in cfg.items() if k in ("bos_token", "eos_token", "unk_token", "pad_token", "additional_special_tokens", "added_tokens_decoder")}
    if "added_tokens_decoder" in kw:
        from tokenizers import AddedToken
        kw["added_tokens_decoder"] = {int(i): AddedToken(**{a: b for a, b in d.items() if a != "special"}, special=d.get("special", False)) if isinstance(d, dict) else d
                                      for i, d in kw["added_tokens_decoder"].items()}
    tok = tq.Qwen4Tokenizer(os.path.join(MODEL_DIR, "tiktoken.model"), **kw)
    return tok


def encoder_module():
    load_tokenizer.__module__  # s'assure que le paquet synthétique existe
    if "qwen4_remote" not in sys.modules:
        pkg = types.ModuleType("qwen4_remote"); pkg.__path__ = [MODEL_DIR]; sys.modules["qwen4_remote"] = pkg
    import qwen4_remote.encoding_qwen4 as eq
    return eq


def load_teacher(dtype=torch.bfloat16, experts_impl=None, log=print):
    """Charge le BF16 en RAM puis place sur le GPU tout sauf la table PLE (placement manuel, sans crochets accelerate).
    `device_map="auto"` a été essayé et écarté (mesuré le 04/12 à 20:16 UTC) : accelerate plaçait la table PLE sur le GPU et
    déchargeait 18 Go de couches en RAM. Les noyaux du Hub (`kernels`) sont désactivés par USE_HUB_KERNELS=NO (posé par le
    serveur) : seules les implémentations PyTorch du fichier de modèle s'exécutent."""
    assert os.environ.get("USE_HUB_KERNELS", "YES").upper() in ("NO", "0", "FALSE", "OFF"), "USE_HUB_KERNELS doit valoir NO"
    from transformers import Qwen4MoeForConditionalGeneration as C
    t = time.time(); kw = {}
    if experts_impl: kw["experts_implementation"] = experts_impl
    m = C.from_pretrained(MODEL_DIR, dtype=dtype, **kw)
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    t1 = time.time(); lm = m.model.language_model
    m.model.visual.to("cuda"); m.lm_head.to("cuda"); lm.embed_tokens.to("cuda"); lm.rotary_emb.to("cuda"); lm.hyper_connection_mixer.to("cuda")
    for L in lm.layers:
        if L.ple is None: L.to("cuda"); continue
        for cn, child in L.named_children():
            if cn != "ple": child.to("cuda")
        for cn, child in L.ple.named_children():
            if cn != "ple_embedding": child.to("cuda")
        pe = L.ple.ple_embedding
        for bn in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"): setattr(pe, bn, getattr(pe, bn).to("cuda"))
    dev = {}
    for n, p in list(m.named_parameters()) + list(m.named_buffers()): dev[str(p.device)] = dev.get(str(p.device), 0) + p.numel() * p.element_size()
    log("[q4_model] lu en %.1fs, placé en %.1fs ; octets par périphérique : %s ; experts=%s ; attention=%s" % (
        t1 - t, time.time() - t1, {k: round(v / 1e9, 3) for k, v in dev.items()}, m.config.text_config._experts_implementation, m.config.text_config._attn_implementation))
    return m


# ------------------------------------------------------------------------------------------------ familles
def family(name):
    """Famille d'un paramètre (noms du modèle Transformers, sans préfixe 'model.language_model.' requis)."""
    k = name
    if k.startswith("mtp."): return "mtp"
    if ".visual." in k or k.startswith("visual."): return "vision"
    if "ngram_embedding" in k: return "ple_table"
    if ".ple." in k: return "ple_proj"
    if "embed_tokens" in k: return "embed"
    if k.startswith("lm_head"): return "tete"
    if ".mlp.experts." in k: return "experts"
    if ".mlp.shared_expert_gate" in k: return "petits"
    if ".mlp.shared_expert." in k: return "partage"
    if ".mlp.gate." in k: return "routeur"
    if "hyper_connection" in k: return "hc" if k.endswith("input_mix_weight_down.weight") or k.endswith("input_mix_weight_up.weight") else "petits"
    if ".linear_attn." in k: return "deltanet" if (".in_proj_" in k or ".out_proj." in k) else "petits"
    if ".self_attn.indexer.index_qk_proj" in k: return "indexeur"
    if ".self_attn." in k: return "qsa" if "_proj." in k else "petits"
    return "petits"


# ------------------------------------------------------------------------------------------------ restauration depuis le disque
def _index():
    if _IDX: return _IDX
    for f in sorted(os.listdir(MODEL_DIR)):
        if not f.endswith(".safetensors"): continue
        with open(os.path.join(MODEL_DIR, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n))
        for k in hdr:
            if k != "__metadata__": _IDX[k] = f
    return _IDX


@torch.no_grad()
def restore(model, names=None, pred=None, log=None):
    """Remet les poids du professeur (lus dans les safetensors) pour les paramètres `names` ou ceux qui vérifient `pred(nom)`.
    La table PLE (128 fragments dans le checkpoint) n'est restaurée que si elle est demandée explicitement par `pred`."""
    from safetensors import safe_open
    idx = _index(); P = dict(model.named_parameters()); todo = {}
    for n, p in P.items():
        if names is not None and n not in names: continue
        if pred is not None and not pred(n): continue
        if "ngram_embedding" in n:
            if pred is None or not pred(n): continue
            todo.setdefault("__ple__", []).append(n); continue
        if n not in idx: raise KeyError(n)
        todo.setdefault(idx[n], []).append(n)
    t = time.time(); nb = 0
    for f, ns in todo.items():
        if f == "__ple__":
            for n in ns:
                base = n[: -len(".weight")]; off = 0; p = P[n]
                for s in range(128):
                    key = f"{base}.shard_{s}.weight"
                    with safe_open(os.path.join(MODEL_DIR, idx[key]), "pt") as fh:
                        w = fh.get_tensor(key)
                    p[off:off + w.shape[0]].copy_(w); off += w.shape[0]; nb += w.numel() * 2
            continue
        with safe_open(os.path.join(MODEL_DIR, f), "pt", device="cpu") as fh:
            for n in ns:
                w = fh.get_tensor(n); P[n].copy_(w.to(P[n].device)); nb += w.numel() * w.element_size()
    if log: log("[q4_model] restauré %d tenseurs, %.2f Go en %.1fs" % (sum(len(v) for v in todo.values()), nb / 1e9, time.time() - t))
    return nb
