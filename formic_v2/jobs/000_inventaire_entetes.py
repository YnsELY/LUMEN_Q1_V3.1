"""Formic V2 — C0/A : inventaire des tenseurs du checkpoint BF16 depuis les en-têtes safetensors (aucun poids chargé).
Nouveau fichier (pas de fichier parent) ; même esprit que formic_inkling/results/checkpoint_headers_inkling.json."""
import json, os, struct, sys, hashlib, collections, re
M = "/workspace/models/qwen4-35b-a3b"
OUT = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
files = sorted(f for f in os.listdir(M) if f.endswith(".safetensors"))
T = {}; per_file = {}
for f in files:
    p = os.path.join(M, f)
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n))
    meta = hdr.pop("__metadata__", None)
    per_file[f] = dict(bytes=os.path.getsize(p), tensors=len(hdr), header_bytes=n, metadata=meta)
    for k, v in hdr.items():
        T[k] = dict(file=f, dtype=v["dtype"], shape=v["shape"], nbytes=v["data_offsets"][1] - v["data_offsets"][0])
def fam(k):
    if k.startswith("mtp."): return "mtp"
    if ".visual." in k: return "vision"
    if "ngram_embedding" in k: return "ple_table"
    if ".ple." in k: return "ple_autres"
    if "embed_tokens" in k: return "embed"
    if k.startswith("lm_head"): return "lm_head"
    if ".mlp.experts." in k: return "experts_routes"
    if ".mlp.shared_expert_gate" in k: return "porte_expert_partage"
    if ".mlp.shared_expert." in k: return "expert_partage"
    if ".mlp.gate." in k: return "routeur"
    if "hyper_connection" in k: return "hyper_connexions"
    if ".linear_attn." in k: return "deltanet"
    if ".self_attn.indexer." in k: return "qsa_indexeur"
    if ".self_attn." in k: return "qsa"
    return "autres"
F = collections.OrderedDict()
for k, v in T.items():
    f = fam(k); d = F.setdefault(f, dict(tensors=0, params=0, bytes=0, dtypes={}))
    n = 1
    for s in v["shape"]: n *= s
    d["tensors"] += 1; d["params"] += n; d["bytes"] += v["nbytes"]; d["dtypes"][v["dtype"]] = d["dtypes"].get(v["dtype"], 0) + 1
tot = sum(d["params"] for d in F.values())
# formes distinctes par motif (indices de couche/expert remplacés)
pat = collections.OrderedDict()
for k, v in T.items():
    kk = re.sub(r"\.\d+\.", ".N.", k); kk = re.sub(r"\.\d+$", ".N", kk)
    d = pat.setdefault(kk, dict(count=0, shapes={}, dtype=v["dtype"], family=fam(k)))
    d["count"] += 1; s = str(v["shape"]); d["shapes"][s] = d["shapes"].get(s, 0) + 1
json.dump(dict(model_dir=M, files=per_file, families=F, total_params=tot, total_bytes=sum(v["bytes"] for v in per_file.values()),
               patterns=pat, tensors=T), open(OUT + "/checkpoint_headers_qwen4.json", "w"), indent=0)
print("fichiers", len(files), "tenseurs", len(T), "paramètres", tot, "octets", sum(v["bytes"] for v in per_file.values()))
for f, d in F.items(): print("%-22s tenseurs %6d  params %15d  (%.3f Mds)  octets %.3f Go  %s" % (f, d["tensors"], d["params"], d["params"] / 1e9, d["bytes"] / 1e9, d["dtypes"]))
print("--- motifs")
for k, d in pat.items(): print("%-95s x%-6d %s %s" % (k, d["count"], d["dtype"], list(d["shapes"].items())[:3]))
