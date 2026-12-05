"""Formic V2 — phase A, § 4.1 : inventaire des tenseurs par rôle à l'inférence et octets lus par jeton généré (estimés) à plusieurs débits.
Nouveau fichier ; lit results/checkpoint_headers_qwen4.json (en-têtes safetensors, mesuré). CPU seulement."""
import json, math, re, collections, sys
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
T = json.load(open(RES + "/checkpoint_headers_qwen4.json"))["tensors"]
def fam(k):
    if k.startswith("mtp."): return "mtp"
    if ".visual." in k: return "vision"
    if "ngram_embedding" in k: return "ple_table"
    if ".ple." in k: return "ple_proj" if ("key_proj" in k or "value_proj" in k) else "petits"
    if "embed_tokens" in k: return "embed"
    if k.startswith("lm_head"): return "tete"
    if ".mlp.experts." in k: return "experts"
    if ".mlp.shared_expert_gate" in k: return "petits"
    if ".mlp.shared_expert." in k: return "partage"
    if ".mlp.gate." in k: return "routeur"
    if "hyper_connection" in k: return "hc" if ("input_mix_weight_down" in k or "input_mix_weight_up" in k) else "petits"
    if ".linear_attn." in k: return "deltanet" if (".in_proj_qkv" in k or ".in_proj_z" in k or ".out_proj." in k) else "petits"
    if ".self_attn.indexer.index_qk_proj" in k: return "indexeur"
    if ".self_attn." in k: return "qsa" if "_proj." in k else "petits"
    return "petits"
F = collections.OrderedDict()
for k, v in T.items():
    f = fam(k); n = math.prod(v["shape"]); d = F.setdefault(f, dict(tensors=0, params=0)); d["tensors"] += 1; d["params"] += n
role = dict(experts=("VRAM", "8 experts sur 256 par couche et par jeton"), partage=("VRAM", "lu en entier à chaque jeton"), deltanet=("VRAM", "lu en entier à chaque jeton (30 couches)"),
            qsa=("VRAM", "lu en entier à chaque jeton (10 couches)"), indexeur=("VRAM", "lu en entier à chaque jeton (10 couches)"), hc=("VRAM", "lu en entier à chaque jeton (81 connexions hyper)"),
            routeur=("VRAM", "lu en entier à chaque jeton"), tete=("VRAM", "lue en entier à chaque jeton (248 320 lignes)"), embed=("VRAM ou RAM", "1 ligne par jeton"),
            ple_table=("RAM ou SSD", "16 lignes de 128 par jeton"), ple_proj=("VRAM", "lu en entier à chaque jeton (couche 2)"), petits=("VRAM", "normes, convolutions, portes, biais"),
            mtp=("VRAM", "1 couche par jeton proposé (8 experts sur 256) ; partage embed et tête"), vision=("VRAM ou RAM", "une fois par image / par requête"))
per_tok = dict(experts=8 * (1024 * 2048 + 2048 * 512) * 40, partage=F["partage"]["params"], deltanet=F["deltanet"]["params"], qsa=F["qsa"]["params"], indexeur=F["indexeur"]["params"],
               hc=F["hc"]["params"], routeur=F["routeur"]["params"], tete=F["tete"]["params"], embed=2048, ple_table=16 * 128, ple_proj=F["ple_proj"]["params"], petits=F["petits"]["params"])
out = dict(families={}, per_token_params=per_tok, per_token_total=sum(per_tok.values()))
for f, d in F.items():
    out["families"][f] = dict(d, bf16_bytes=2 * d["params"], where=role[f][0], read=role[f][1], params_read_per_token=per_tok.get(f, 0))
core = [f for f in F if f not in ("ple_table", "vision")]
out["core_params"] = sum(F[f]["params"] for f in core); out["text_params"] = sum(F[f]["params"] for f in core if f != "mtp")
# octets lus par jeton généré selon les débits (bpw) par groupe : experts / denses (partage, deltanet, qsa, tête) / hc / reste en BF16
def bytes_per_token(b_exp, b_dense, b_hc, b_small=16.0):
    b = 0.0
    for f, n in per_tok.items():
        bw = b_exp if f == "experts" else b_dense if f in ("partage", "deltanet", "qsa", "tete") else b_hc if f == "hc" else b_small
        if f == "embed": bw = b_dense
        if f == "ple_table": bw = 4.0
        b += n * bw / 8
    return b
out["bytes_per_token"] = {}
for name, (be, bd, bh) in dict(BF16=(16, 16, 16), temoin_11Go=(2.19, 3.19, 16), hc_4bits=(2.3, 3.3, 4), coeur_7Go=(1.4, 2.4, 3.4), coeur_15Go=(3.1, 4.1, 5.1)).items():
    out["bytes_per_token"][name] = dict(experts_bpw=be, denses_bpw=bd, hc_bpw=bh, bytes=bytes_per_token(be, bd, bh))
json.dump(out, open(RES + "/inventaire_qwen4.json", "w"), indent=1, ensure_ascii=False)
print("%-10s %7s %16s %9s  %-12s %14s  %s" % ("famille", "tens.", "poids", "Go BF16", "où", "poids lus/jeton", "lecture"))
for f, d in sorted(out["families"].items(), key=lambda x: -x[1]["params"]):
    print("%-10s %7d %16d %9.3f  %-12s %14d  %s" % (f, d["tensors"], d["params"], d["bf16_bytes"] / 1e9, d["where"], d["params_read_per_token"], d["read"]))
print("cœur (tout sauf PLE et Vision) : %.3f Mds ; texte : %.3f Mds ; lus par jeton : %.3f Mds (experts %.1f %%)" % (out["core_params"] / 1e9, out["text_params"] / 1e9, out["per_token_total"] / 1e9, 100 * per_tok["experts"] / out["per_token_total"]))
for k, v in out["bytes_per_token"].items(): print("octets lus par jeton, %-12s : %.3f Go" % (k, v["bytes"] / 1e9))
