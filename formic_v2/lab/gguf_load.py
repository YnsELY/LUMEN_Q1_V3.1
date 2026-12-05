"""Formic V2 — charge un GGUF concurrent (architecture llama.cpp « qwen4exp ») dans le graphe PyTorch du professeur, pour le mesurer
avec le même protocole P-Q que LUMEN (mêmes fenêtres, même professeur BF16, même graphe).

Principe. Chaque tenseur QUANTIFIÉ du GGUF est déquantifié par l'implémentation de référence (lab/gguf_deq.py), remis dans la disposition
du checkpoint Hugging Face, comparé au poids du professeur (erreur relative : un mauvais appariement donne ~1,4, une quantification 0,004 à
0,5), puis écrit dans le modèle. Les tenseurs stockés sans perte (F32, F16, BF16) ne sont pas écrits : le poids du professeur est gardé, et
l'égalité est vérifiée pour ceux dont la disposition est connue. La table PLE du GGUF remplace celle du professeur le temps de la mesure.

Dispositions constatées sur les fichiers (05/12/2026, jobs/110, scratch deq_test*.py) :
  * les dimensions GGUF sont l'inverse des dimensions PyTorch ;
  * experts : ffn_gate_exps = gate_up_proj[:, :512], ffn_up_exps = gate_up_proj[:, 512:], ffn_down_exps = down_proj ;
  * DeltaNet : le convertisseur réordonne les 32 têtes « paires puis impaires » (PI) par blocs de 128 : attn_qkv_gate = [q ; k ; v[PI] ;
    z[PI]] (lignes), ssm_out = out_proj[:, PI] (colonnes), ssm_beta_alpha = [in_proj_b[PI] ; in_proj_a[PI]] ;
  * connexions hyper : hc_*_down_inject = [input_mix_weight_down ; block_inject_weight] (256 + 4 lignes) ; normes hc_*_norm = hc_norm + 1
    (le checkpoint stocke l'écart à 1 ; équivalent, sans perte, non chargé) ; ssm_a = −exp(A_log)[PI], ssm_dt.bias = dt_bias[PI] (sans perte) ;
  * le bloc 40 (« nextn ») est le MTP : il n'entre pas dans la KL du texte, il n'est pas chargé (ses octets sont comptés à part).
Limite : les poids déquantifiés (FP32) sont arrondis en BF16 pour passer dans le même graphe que le professeur et que LUMEN (erreur
relative ajoutée ~0,1 %, sous l'erreur de quantification de tous les tenseurs sauf les Q8_0, où elle est du même ordre)."""
import os, sys, re, json, struct, time, subprocess, shutil, gc
import numpy as np, torch

DEQ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_deq.py")
SHM = "/dev/shm/gguf_deq"; DEPS = "/workspace/work_v2/pydeps"; LM = "model.language_model."
LOSSLESS = ("F32", "F16", "BF16"); R = 1250028; PLE_ROWS = 160003584
PI = list(range(0, 32, 2)) + list(range(1, 32, 2))
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _types():
    if DEPS not in sys.path: sys.path.insert(0, DEPS)
    import gguf
    return {int(t): t.name for t in gguf.GGMLQuantizationType}, {t.name: v for t, v in gguf.GGML_QUANT_SIZES.items()}


class _Buf:
    def __init__(s, b): s.b = b; s.o = 0
    def rd(s, fmt):
        v = struct.unpack_from(fmt, s.b, s.o)[0]; s.o += struct.calcsize(fmt); return v
    def st(s):
        n = s.rd("<Q")
        if s.o + n > len(s.b): raise IndexError
        v = s.b[s.o:s.o + n]; s.o += n; return v.decode("utf-8", "replace")
    def val(s, t):
        if t == 8: return s.st()
        if t == 9:
            et = s.rd("<I"); n = s.rd("<Q")
            if et in FMT:
                sz = struct.calcsize(FMT[et])
                if s.o + sz * n > len(s.b): raise IndexError
                first = [struct.unpack_from(FMT[et], s.b, s.o + i * sz)[0] for i in range(min(n, 64))]; s.o += sz * n
                return dict(n=n, first=first)
            vals = [s.val(et) for _ in range(n)]
            return dict(n=n, first=vals[:8])
        return s.rd(FMT[t])


def read_header(path):
    """-> (métadonnées, {nom: dict(file, shape PyTorch, qtype, offset absolu, nbytes, n)}, octets d'en-tête)"""
    TY, SZ = _types(); size = os.path.getsize(path); n = 64 << 20
    while True:
        with open(path, "rb") as f: b = f.read(min(n, size))
        try:
            s = _Buf(b); assert b[:4] == b"GGUF", b[:8]; s.o = 4
            ver = s.rd("<I"); nt = s.rd("<Q"); nk = s.rd("<Q"); kv = {}
            for _ in range(nk):
                k = s.st(); t = s.rd("<I"); kv[k] = s.val(t)
            ts = []
            for _ in range(nt):
                name = s.st(); nd = s.rd("<I"); dims = [s.rd("<Q") for _ in range(nd)]; ty = s.rd("<I"); off = s.rd("<Q"); ts.append((name, dims, TY[ty], off))
            al = kv.get("general.alignment", 32); start = (s.o + al - 1) // al * al; break
        except (struct.error, IndexError):
            if n >= size: raise
            n *= 4
    out = {}
    for name, dims, ty, off in ts:
        shape = tuple(reversed(dims)); cnt = int(np.prod(shape)) if shape else 1
        if ty in SZ: bs, tsz = SZ[ty]; nb = cnt // bs * tsz; assert cnt % bs == 0, (name, shape, ty)
        else: raise KeyError(f"type {ty} inconnu pour {name}")
        out[name] = dict(file=path, shape=shape, qtype=ty, offset=start + off, nbytes=nb, n=cnt)
    return kv, out, start


def _hidx(dev): return torch.cat([torch.arange(h * 128, h * 128 + 128) for h in PI]).to(dev)


def handler(name):
    """-> (famille, ref(P) -> tenseur du professeur dans la disposition GGUF, write(P, x)) ; ref = None si la disposition n'est pas connue."""
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    def direct(fam, hf):
        def w(P, x): P[hf].data.copy_(x.to(P[hf].dtype))
        return fam, (lambda P: P[hf].data), w
    def plus1(fam, hf):          # normes des connexions hyper : le checkpoint HF stocke (gain − 1), le GGUF stocke le gain (constaté : GGUF = HF + 1, exact)
        def w(P, x): P[hf].data.copy_((x.float() - 1).to(P[hf].dtype))
        return fam, (lambda P: P[hf].data.float() + 1), w
    if not m:
        g = {"output.weight": ("tete", "lm_head.weight"), "token_embd.weight": ("embed", LM + "embed_tokens.weight"),
             "output_hc_down.weight": ("hc", LM + "hyper_connection_mixer.input_mix_weight_down.weight"), "output_hc_up.weight": ("hc", LM + "hyper_connection_mixer.input_mix_weight_up.weight"),
             "output_hc_norm.weight": ("petits", LM + "hyper_connection_mixer.hc_norm.weight")}
        if name == "output_hc_norm.weight": return plus1(*g[name])
        if name in g: return direct(*g[name])
        if name == "per_layer_token_embd.weight": return "ple", None, None
        return "petits", None, None
    i = int(m.group(1)); k = m.group(2); L = f"{LM}layers.{i}."
    if i >= 40: return "mtp", None, None
    d = {"ffn_down_exps.weight": ("experts", "mlp.experts.down_proj"), "ffn_gate_shexp.weight": ("partage", "mlp.shared_expert.gate_proj.weight"),
         "ffn_up_shexp.weight": ("partage", "mlp.shared_expert.up_proj.weight"), "ffn_down_shexp.weight": ("partage", "mlp.shared_expert.down_proj.weight"),
         "attn_q.weight": ("qsa", "self_attn.q_proj.weight"), "attn_k.weight": ("qsa", "self_attn.k_proj.weight"), "attn_v.weight": ("qsa", "self_attn.v_proj.weight"),
         "attn_output.weight": ("qsa", "self_attn.o_proj.weight"), "hc_attn_up.weight": ("hc", "attn_hyper_connection.input_mix_weight_up.weight"),
         "hc_ffn_up.weight": ("hc", "mlp_hyper_connection.input_mix_weight_up.weight"), "ple_key.weight": ("ple_proj", "ple.key_proj.weight"), "ple_value.weight": ("ple_proj", "ple.value_proj.weight"),
         "ffn_gate_inp.weight": ("routeur", "mlp.gate.weight"), "hc_attn_norm.weight": ("petits", "attn_hyper_connection.hc_norm.weight"), "hc_ffn_norm.weight": ("petits", "mlp_hyper_connection.hc_norm.weight"),
         "ssm_norm.weight": ("petits", "linear_attn.norm.weight")}
    if k in ("hc_attn_norm.weight", "hc_ffn_norm.weight"): return plus1(d[k][0], L + d[k][1])
    if k in d: return direct(d[k][0], L + d[k][1])
    if k in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
        hf = L + "mlp.experts.gate_up_proj"; a = 0 if k.startswith("ffn_gate") else 512
        def w(P, x): P[hf].data[:, a:a + 512].copy_(x.to(P[hf].dtype))
        return "experts", (lambda P: P[hf].data[:, a:a + 512]), w
    if k in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
        hc = L + ("attn_hyper_connection." if "attn" in k else "mlp_hyper_connection."); dn = hc + "input_mix_weight_down.weight"; ij = hc + "block_inject_weight.weight"
        def w(P, x): P[dn].data.copy_(x[:256].to(P[dn].dtype)); P[ij].data.copy_(x[256:].to(P[ij].dtype))
        return "hc", (lambda P: torch.cat([P[dn].data, P[ij].data], 0)), w
    if k == "attn_qkv_gate.weight":
        qkv = L + "linear_attn.in_proj_qkv.weight"; z = L + "linear_attn.in_proj_z.weight"
        def ref(P): ix = _hidx(P[qkv].device); return torch.cat([P[qkv].data[:4096], P[qkv].data[4096:][ix], P[z].data[ix]], 0)
        def w(P, x):
            ix = _hidx(P[qkv].device); x = x.to(P[qkv].dtype)
            P[qkv].data[:4096].copy_(x[:4096]); P[qkv].data[4096 + ix] = x[4096:8192]; P[z].data[ix] = x[8192:]
        return "deltanet", ref, w
    if k == "ssm_out.weight":
        hf = L + "linear_attn.out_proj.weight"
        def w(P, x): P[hf].data[:, _hidx(P[hf].device)] = x.to(P[hf].dtype)
        return "deltanet", (lambda P: P[hf].data[:, _hidx(P[hf].device)]), w
    if k == "ssm_beta_alpha.weight":
        a = L + "linear_attn.in_proj_a.weight"; b = L + "linear_attn.in_proj_b.weight"
        def w(P, x): x = x.to(P[a].dtype); P[b].data[PI] = x[:32]; P[a].data[PI] = x[32:]
        return "petits", (lambda P: torch.cat([P[b].data[PI], P[a].data[PI]], 0)), w
    if k.startswith("indexer.") and k.endswith("proj.weight"): return "indexeur", None, None
    return "petits", None, None


def _raw(t):
    """Tenseur stocké sans perte, lu directement dans le GGUF (FP32)."""
    mm = np.memmap(t["file"], mode="r", dtype=np.uint8, offset=t["offset"], shape=(t["nbytes"],)); a = np.asarray(mm)
    if t["qtype"] == "F32": x = torch.from_numpy(a.view(np.float32).copy())
    elif t["qtype"] == "F16": x = torch.from_numpy(a.view(np.float16).copy()).float()
    else: x = torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16).float()
    return x.view(t["shape"])


def _deq(tasks, out, nproc, log):
    if not tasks: return
    os.makedirs(out, exist_ok=True); spec = out + "/_spec.json"; json.dump(dict(out=out, nproc=nproc, tasks=tasks), open(spec, "w"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-B", DEQ, spec], capture_output=True, text=True, env=env)
    if r.returncode != 0: raise RuntimeError("gguf_deq : " + (r.stdout + r.stderr)[-1500:])
    os.remove(spec)


def restore_ple(model):
    emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    if hasattr(emb, "_formic_orig"):
        emb.weight.data = emb._formic_orig; del emb._formic_orig; gc.collect(); return True
    return False


@torch.no_grad()
def load(model, files, tag, group_layers=8, nproc=100, lim=0.8, log=print):
    """Charge le GGUF (un ou plusieurs fichiers) dans le modèle. Appeler après Q.restore_teacher(). Retourne le compte rendu."""
    t0 = time.time(); P = dict(model.named_parameters()); T = {}; hdr = 0; kv0 = {}
    for f in files:
        kv, ts, start = read_header(f); T.update(ts); hdr += start
        if not kv0 and "general.architecture" in kv: kv0 = kv
    out = f"{SHM}/{tag}"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    fam = {}; rep = {}; groups = {}
    def add(f, t, loaded):
        e = fam.setdefault(f, dict(bytes=0, params=0, tensors=0, loaded=0, types={})); e["bytes"] += t["nbytes"]; e["params"] += t["n"]; e["tensors"] += 1; e["loaded"] += int(loaded)
        e["types"][t["qtype"]] = e["types"].get(t["qtype"], 0) + t["nbytes"]
    for name, t in T.items():
        f, ref, w = handler(name); m = re.match(r"blk\.(\d+)\.", name); b = int(m.group(1)) if m else -1
        if f in ("mtp", "ple"): add(f, t, False); continue
        if t["qtype"] not in LOSSLESS and ref is None: raise RuntimeError(f"tenseur quantifié sans disposition connue : {name} {t['shape']} {t['qtype']}")
        add(f, t, t["qtype"] not in LOSSLESS); groups.setdefault(-1 if b < 0 else b // group_layers, []).append(name)
    errs = {}; n_loaded = 0; n_checked = 0; unverified = 0
    for g in sorted(groups):
        names = groups[g]; q = [n for n in names if T[n]["qtype"] not in LOSSLESS]; tq = time.time()
        _deq([dict(file=T[n]["file"], offset=T[n]["offset"], nbytes=T[n]["nbytes"], qtype=T[n]["qtype"], n=T[n]["n"], name=n) for n in q], out, nproc, log)
        tq = time.time() - tq
        for n in names:
            t = T[n]; f, ref, w = handler(n)
            if t["qtype"] in LOSSLESS:
                if ref is None: unverified += 1; continue
                x = _raw(t).cuda(); r = ref(P).float(); assert tuple(x.shape) == tuple(r.shape), (n, x.shape, r.shape)
                e = float((x - r).norm() / r.norm().clamp_min(1e-20)); n_checked += 1
                if e > 2e-3: raise RuntimeError(f"tenseur sans perte différent du professeur : {n} {t['qtype']} erreur {e:.4f}")
                continue
            p = f"{out}/{n}.bf16"; x = torch.from_numpy(np.fromfile(p, dtype=np.int16)).view(torch.bfloat16).view(t["shape"]).cuda(); os.remove(p)
            r = ref(P).float(); assert tuple(x.shape) == tuple(r.shape), (n, x.shape, r.shape)
            e = float((x.float() - r).norm() / r.norm().clamp_min(1e-20))
            if not e < lim: raise RuntimeError(f"appariement douteux : {n} {t['shape']} {t['qtype']} erreur relative {e:.3f}")
            w(P, x); n_loaded += 1; errs.setdefault((f, t["qtype"]), []).append(e); rep[n] = [t["qtype"], round(e, 5)]
            del x, r
        log(f"[gguf {tag}] groupe {g} : {len(q)} tenseurs déquantifiés en {tq:.0f}s, chargés ; {time.time() - t0:.0f}s")
    # --- table PLE
    t = T.get("per_layer_token_embd.weight"); ple = None
    if t is not None:
        assert t["shape"] == (PLE_ROWS, 128), t["shape"]
        emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding; orig = getattr(emb, "_formic_orig", emb.weight.data)
        if t["qtype"] in LOSSLESS: ple = dict(qtype=t["qtype"], note="table sans perte : table du professeur gardée")
        else:
            TY, SZ = _types(); bs, tsz = SZ[t["qtype"]]; per = R * 128 // bs * tsz; new = torch.empty((PLE_ROWS, 128), dtype=torch.bfloat16); pe = []; tp = time.time()
            for g in range(0, 128, 32):
                _deq([dict(file=t["file"], offset=t["offset"] + s * per, nbytes=per, qtype=t["qtype"], n=R * 128, name=f"ple_{s}") for s in range(g, g + 32)], out, nproc, log)
                for s in range(g, g + 32):
                    p = f"{out}/ple_{s}.bf16"; new[s * R:(s + 1) * R] = torch.from_numpy(np.fromfile(p, dtype=np.int16)).view(torch.bfloat16).view(R, 128); os.remove(p)
                    if s % 16 == 0 or s == 127:
                        x = new[s * R:(s + 1) * R].cuda().float(); r = orig[s * R:(s + 1) * R].cuda().float(); e = float((x - r).norm() / r.norm()); pe.append(e); del x, r
                        if not e < lim: raise RuntimeError(f"table PLE : fragment {s} erreur relative {e:.3f}")
            emb._formic_orig = orig; emb.weight.data = new
            ple = dict(qtype=t["qtype"], bytes=t["nbytes"], bpw=8 * t["nbytes"] / t["n"], rel_err_mean=float(np.mean(pe)), rel_err_max=float(np.max(pe)), fragments_checked=len(pe), seconds=time.time() - tp)
            log(f"[gguf {tag}] table PLE {t['qtype']} : {t['nbytes'] / 1e9:.2f} Go, erreur relative {ple['rel_err_mean']:.4f} ; {time.time() - tp:.0f}s")
    shutil.rmtree(out, ignore_errors=True)
    for e in fam.values(): e["bpw"] = 8 * e["bytes"] / max(e["params"], 1)
    text = sum(e["bytes"] for f, e in fam.items() if f not in ("mtp", "ple")); mtp = fam.get("mtp", {}).get("bytes", 0); pleb = fam.get("ple", {}).get("bytes", 0)
    info = dict(tag=tag, files=[dict(path=f, bytes=os.path.getsize(f), prov=(json.load(open(f + ".prov.json")) if os.path.exists(f + ".prov.json") else None)) for f in files],
                arch=kv0.get("general.architecture"), quantized_by=kv0.get("general.quantized_by"), file_type=kv0.get("general.file_type"), imatrix=kv0.get("quantize.imatrix.dataset"),
                file_bytes=sum(os.path.getsize(f) for f in files), header_bytes=hdr, text_bytes=text, mtp_bytes=mtp, ple_bytes=pleb, core_bytes=text + mtp + hdr,
                families=fam, rel_err={f"{f}:{q}": dict(n=len(v), mean=float(np.mean(v)), max=float(np.max(v))) for (f, q), v in sorted(errs.items())},
                tensors_loaded=n_loaded, lossless_checked=n_checked, lossless_unverified_small=unverified, ple=ple, tensors=rep, seconds=time.time() - t0)
    log(f"[gguf {tag}] {n_loaded} tenseurs quantifiés chargés, {n_checked} sans perte vérifiés égaux au professeur, {unverified} petits non vérifiés ; texte {text / 1e9:.3f} Go, MTP {mtp / 1e9:.3f} Go, "
        f"table PLE {pleb / 1e9:.3f} Go ; {time.time() - t0:.0f}s")
    log("      bpw par famille : " + " ".join(f"{f}={e['bpw']:.2f}" for f, e in sorted(fam.items())))
    return info
