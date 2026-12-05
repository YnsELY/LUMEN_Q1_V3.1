"""Formic V2 — passe E8-LDLQ pour Qwen4-35B-A3B (recette F1 + V4 transposée).
Dérivé de formic_inkling/lab/ink_quant.py (Gram par expert, seuil n_min, ldl_prepare_batched / ldlq_rows_batched, q_dense,
calage des multiplicateurs par estimation E8 au plus proche, export vers le codec) et, pour l'ordre séquentiel COUCHE PAR COUCHE
sur les entrées de l'élève, de la passe F1 (formic_arch/lab/seq.py : ldlq_pass).

Ce que l'architecture de Qwen4 change (mandat § 4.3) :
  * état résiduel = 4 flux de 2048 (8192) ; chaque bloc lit un mélange 2048 calculé par une « connexion hyper »
    (hc_norm -> input_mix_weight_down 8192->256 -> silu -> input_mix_weight_up 256->8192 -> sigmoïde -> moyenne des 4 flux).
    Le Gram de chaque linéaire est capturé sur SON entrée réelle : sortie du mélange pour les projections d'entrée du bloc,
    hc_norm(état) pour `down`, silu(down/4) pour `up`.
  * la pile est simple (pas de boucle, pas de résidu d'attention) : on peut revenir à la passe couche par couche de F1 au lieu
    des groupes de couches de V1.5. Les états de calibration de l'élève (N × 2048 × 8192, BF16) restent sur le GPU ; les
    couches sont montées sur le GPU une par une (les autres attendent en RAM), la table PLE ne quitte jamais la RAM.
  * MoE 256 × 8 + expert partagé : Gram par expert routé (seuil n_min = 4 × dimension d'entrée, sinon E8 au plus proche),
    expert partagé traité comme un MLP dense (Gram de tous les jetons) ; routeurs bit à bit.
  * ordre dans une couche : [PLE] -> hc(attention) -> projections d'entrée du bloc (même Gram) -> projection de sortie ->
    hc(MoE) -> gate_up des experts et gate/up du partagé -> down des experts et du partagé.
Non quantifiés (bit à bit, BF16, comptés) : routeurs, normes, convolutions, A_log, dt_bias, in_proj_a / in_proj_b (32 × 2048),
block_inject_weight (4 × 8192), shared_expert_gate, et par défaut l'indexeur QSA (640 × 2048) et les projections PLE.
"""
import os, sys, json, time, math, glob, shutil, subprocess
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import formic_q as fq
import q4_model

S = globals().get("S") or {}
CODEC = "/workspace/LUMEN_Q1_V3.1/formic_v2/codec"
PKG_ROOT = "/workspace/work_v2/packages"
SHM = "/dev/shm/formic_v2_export"
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"
NE = 256
fq.set_limit(16384)          # table des coquilles jusqu'à ~8 bpw (2048 comptait à tort des échappements au-delà de ~5,5 bpw dans le coût IDÉAL ; les octets réels n'étaient pas touchés)


def _row_steps_fp16(W, multiplier):
    """Correctif V2 de fq.row_steps (formic_q.py reste inchangé) : le plancher 6e-8 de la règle de référence n'est pas représentable en
    FP16 (le plus petit sous-normal vaut 5,96e-8) ; le pas utilisé pour quantifier différait alors du pas écrit dans le fichier pour les
    lignes quasi nulles (constaté à la relecture du bloc Vision, 04/12 21:06 UTC). On arrondit donc de nouveau en FP16 après le plancher :
    le pas de calcul est exactement le pas du fichier. Sans effet sur les lignes dont le pas dépasse 6e-8."""
    rms = W.float().pow(2).mean(1).sqrt()
    s = (multiplier * rms).clamp_min(1e-12)
    s = torch.where(rms == 0, torch.ones_like(s), s)
    return s.to(torch.float16).float().clamp_min(6e-8).to(torch.float16).float()


fq.row_steps = _row_steps_fp16
FAMS = ("experts", "partage", "deltanet", "qsa", "hc", "embed", "tete", "indexeur", "ple_proj")


def init(model):
    S["model"] = model; S["lm"] = model.model.language_model
    return S


# ------------------------------------------------------------------------------------------------ placement
def layer_to(L, dev):
    """Déplace une couche de décodeur sans jamais toucher la table PLE (qui reste en RAM)."""
    for cn, child in L.named_children():
        if cn != "ple": child.to(dev)
    if getattr(L, "ple", None) is not None:
        for cn, child in L.ple.named_children():
            if cn != "ple_embedding": child.to(dev)
        pe = L.ple.ple_embedding
        for bn in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"): setattr(pe, bn, getattr(pe, bn).to(dev))


def all_layers_to(dev):
    t = time.time()
    for L in S["lm"].layers: layer_to(L, dev)
    if dev == "cpu": torch.cuda.empty_cache()
    return time.time() - t


def restore_teacher(log=print):
    """Remet tous les poids du professeur (hors table PLE) depuis les safetensors."""
    all_layers_to("cuda")
    return q4_model.restore(S["model"], pred=lambda n: "ngram_embedding" not in n and not n.startswith("model.visual"), log=log)


# ------------------------------------------------------------------------------------------------ matrices
def layer_matrices(i, L):
    """Matrices E8 d'une couche : (nom du paquet, paramètre, famille)."""
    p = f"layers.{i}."; out = []
    for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
        out.append((p + hc + ".input_mix_weight_down", getattr(L, hc).input_mix_weight_down.weight, "hc"))
        out.append((p + hc + ".input_mix_weight_up", getattr(L, hc).input_mix_weight_up.weight, "hc"))
    if L.layer_type == "linear_attention":
        for k in ("in_proj_qkv", "in_proj_z", "out_proj"): out.append((p + "linear_attn." + k, getattr(L.linear_attn, k).weight, "deltanet"))
    else:
        for k in ("q_proj", "k_proj", "v_proj", "o_proj"): out.append((p + "self_attn." + k, getattr(L.self_attn, k).weight, "qsa"))
        out.append((p + "self_attn.indexer.index_qk_proj", L.self_attn.indexer.index_qk_proj.weight, "indexeur"))
    for k in ("gate_proj", "up_proj", "down_proj"): out.append((p + "mlp.shared_expert." + k, getattr(L.mlp.shared_expert, k).weight, "partage"))
    if getattr(L, "ple", None) is not None:
        out.append((p + "ple.key_proj", L.ple.key_proj.weight, "ple_proj")); out.append((p + "ple.value_proj", L.ple.value_proj.weight, "ple_proj"))
    return out


@torch.no_grad()
def _rtn_bits_rows(W2, mult, scale):
    """Bits idéaux E8 au plus proche de lignes échantillonnées W2 [m, n] (× scale), hors pas et en-têtes."""
    r = fq.row_steps(W2, mult); _, h = fq.quantize_rtn(W2, r)
    return fq.bits_from_hist(h) * scale


@torch.no_grad()
def rtn_curves(grid=(0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0), sample=16, force=False, log=print):
    """Courbes « bits E8 au plus proche » par famille et par multiplicateur (lignes échantillonnées), mises en cache.
    Sert à caler les multiplicateurs sur un budget ; les rapports LDLQ / au plus proche mesurés sur une passe corrigent ensuite."""
    path = RES + "/rtn_curves.json"
    if os.path.exists(path) and not force:
        S["curves"] = json.load(open(path)); return S["curves"]
    lm = S["lm"]; t0 = time.time()
    C = {f: dict(params=0, rows=0, mats=0, bits=[0.0] * len(grid)) for f in FAMS}
    def add(fam, W2, n_rows_total, n_mats):
        m, n = W2.shape; sel = W2[::sample] if m >= 4 * sample else W2; sc = n_rows_total / sel.shape[0]
        c = C[fam]; c["params"] += n_rows_total * n; c["rows"] += n_rows_total; c["mats"] += n_mats
        for gi, mu in enumerate(grid): c["bits"][gi] += _rtn_bits_rows(sel.float(), mu, sc)
    add("embed", lm.embed_tokens.weight, lm.embed_tokens.weight.shape[0], 1)
    add("tete", S["model"].lm_head.weight, S["model"].lm_head.weight.shape[0], 1)
    for nm in ("input_mix_weight_down", "input_mix_weight_up"):
        w = getattr(lm.hyper_connection_mixer, nm).weight; add("hc", w, w.shape[0], 1)
    for i, L in enumerate(lm.layers):
        for name, W, fam in layer_matrices(i, L): add(fam, W, W.shape[0], 1)
        ex = L.mlp.experts
        for P in (ex.gate_up_proj, ex.down_proj):
            E_, m, n = P.shape; sel = P[:, ::sample, :].reshape(-1, n)
            c = C["experts"]; c["params"] += E_ * m * n; c["rows"] += E_ * m; c["mats"] += E_
            for gi, mu in enumerate(grid): c["bits"][gi] += _rtn_bits_rows(sel.float(), mu, E_ * m / sel.shape[0])
    out = dict(grid=list(grid), sample=sample, fam=C, seconds=time.time() - t0)
    json.dump(out, open(path, "w"), indent=1); S["curves"] = out
    log("[rtn_curves] %.0fs ; bpw au multiplicateur 1,0 : %s" % (out["seconds"], {f: round(c["bits"][4] / max(c["params"], 1), 3) for f, c in C.items()}))
    return out


def fam_bits(fam, mult, ratio=None):
    """Bits estimés d'une famille au multiplicateur `mult` : codes (interpolation en log2 du multiplicateur) + pas + en-têtes."""
    c = S["curves"]["fam"][fam]; g = S["curves"]["grid"]; x = math.log2(mult); xs = [math.log2(v) for v in g]
    k = max(0, min(len(g) - 2, next((j for j in range(len(g) - 1) if x < xs[j + 1]), len(g) - 2)))
    t = (x - xs[k]) / (xs[k + 1] - xs[k]); b = c["bits"][k] + t * (c["bits"][k + 1] - c["bits"][k])
    return b * (ratio or {}).get(fam, 1.0) + 16 * c["rows"] + 8 * 160 * c["mats"]


def solve_mult(target_bits, rel, ratio=None, fixed=None):
    """Multiplicateur de base m tel que Σ_f bits(f, m × rel[f]) + bits fixes = cible. rel : {famille: facteur} (familles E8 seulement) ;
    fixed : {famille: multiplicateur absolu} (non touché par la bissection)."""
    fixed = fixed or {}
    def tot(m): return sum(fam_bits(f, m * r, ratio) for f, r in rel.items()) + sum(fam_bits(f, v, ratio) for f, v in fixed.items())
    lo, hi = 0.002, 8.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if tot(mid) > target_bits: lo = mid
        else: hi = mid
    m = math.sqrt(lo * hi)
    return m, tot(m)


# ------------------------------------------------------------------------------------------------ E8 batché (repris de ink_quant.py)
def ldl_prepare_batched(H, damp=0.01):
    """H [E,n,n] float64 -> U [E,n,n] fp32, inv/metric [E,n/8,8,8] (même algèbre que fq.ldl_prepare, par expert)."""
    E, n, _ = H.shape
    d = torch.diagonal(H, dim1=1, dim2=2)
    H = H + torch.diag_embed(damp * d.mean(1, keepdim=True).expand(-1, n))
    C = torch.linalg.cholesky(H.flip(1, 2)); del H
    sd = torch.diagonal(C, dim1=1, dim2=2).clone()
    C = C / sd[:, None, :]
    U64 = C.flip(1, 2); del C
    d64 = (sd * sd).flip(1)
    nb = n // 8
    blocks = U64.view(E, nb, 8, nb, 8)[:, torch.arange(nb), :, torch.arange(nb), :]          # [nb,E,8,8]
    blocks = blocks.permute(1, 0, 2, 3).contiguous()
    inv = torch.linalg.inv(blocks).float()
    dd = d64.view(E, nb, 8)
    metric = ((blocks * dd[:, :, None, :]) @ blocks.transpose(-1, -2)).float()
    return U64.float(), inv, metric


@torch.no_grad()
def ldlq_rows_batched(Wp, U, INV, MET, superblock=256):
    """Wp [E,m,n] (coordonnées normalisées W/r). Même boucle que fq.ldlq_rows, vectorisée sur les experts."""
    E_, m, n = Wp.shape
    Err = torch.zeros_like(Wp); Qp = torch.empty_like(Wp)
    ar = torch.arange(E_ * m, device=Wp.device)
    for j0 in range(0, n, superblock):
        j1 = min(n, j0 + superblock)
        Fprev = torch.bmm(Err[:, :, :j0], U[:, :j0, j0:j1]) if j0 else None
        for j in range(j0, j1, 8):
            b = j // 8
            center = Wp[:, :, j:j + 8]
            raw = None
            if Fprev is not None: raw = Fprev[:, :, j - j0:j - j0 + 8]
            if j > j0:
                t = torch.bmm(Err[:, :, j0:j], U[:, j0:j, j:j + 8])
                raw = t if raw is None else raw + t
            if raw is not None: center = center + torch.bmm(raw, INV[:, b])
            c2 = center.reshape(-1, 8)
            cand = fq.e8_candidates(c2)                                          # [E*m,7,8]
            err = c2[:, None, :] - 0.5 * cand
            Mb = MET[:, b].repeat_interleave(m, 0)                               # [E*m,8,8]
            val = torch.einsum('xki,xij,xkj->xk', err, Mb, err)
            u = cand[ar, val.argmin(1)].view(E_, m, 8)
            q = 0.5 * u
            Qp[:, :, j:j + 8] = q
            Err[:, :, j:j + 8] = Wp[:, :, j:j + 8] - q
    del Err
    return Qp


# ------------------------------------------------------------------------------------------------ export
def export_begin(vid, workers=11):
    ind = f"{SHM}/{vid}"; pkg = f"{PKG_ROOT}/{vid}"
    shutil.rmtree(ind, ignore_errors=True); shutil.rmtree(pkg, ignore_errors=True)
    os.makedirs(ind); os.makedirs(pkg)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    procs = [subprocess.Popen([sys.executable, "-I", "-B", CODEC + "/package_v2.py", "worker", ind, pkg], env=env,
                              stdout=open(f"{pkg}/../{vid}.worker{i}.log", "w"), stderr=subprocess.STDOUT) for i in range(workers)]
    S["export"] = dict(ind=ind, pkg=pkg, procs=procs, vid=vid, k=0)
    return pkg


def emit(names, U, r):
    """names : liste de E noms ; U : codes doublés (float, GPU) [E,m,n] ou [m,n] ; r : pas FP16 [E,m] ou [m]."""
    ex = S.get("export")
    if ex is None: return
    if U.dim() == 2: U = U[None]; r = r[None]
    a = float(U.abs().max()); dt = np.int8 if a <= 127 else np.int16
    k = ex["k"]; ex["k"] += 1; base = "%06d" % k
    np.save(os.path.join(ex["ind"], base + ".U.npy"), U.to(torch.int16 if dt == np.int16 else torch.int8).cpu().numpy())
    np.save(os.path.join(ex["ind"], base + ".s.npy"), r.to(torch.float16).cpu().numpy())
    tmp = os.path.join(ex["ind"], base + ".tmp")
    json.dump(dict(U=base + ".U.npy", steps=base + ".s.npy", names=list(names)), open(tmp, "w"))
    os.replace(tmp, os.path.join(ex["ind"], base + ".job.json"))


def export_wait():
    ex = S["export"]
    while any(f.endswith(".job.json") or ".claimed." in f for f in os.listdir(ex["ind"])):
        if any(p.poll() not in (None, 0) for p in ex["procs"]): raise RuntimeError("un processus d'export est mort")
        time.sleep(0.3)


def export_end():
    ex = S.pop("export"); export_wait_ex(ex)
    open(ex["ind"] + "/_END", "w").write("end")
    for p in ex["procs"]: p.wait()
    sys.path.insert(0, CODEC); import package_v2
    man = package_v2.finalize(ex["pkg"]); shutil.rmtree(ex["ind"], ignore_errors=True)
    for f in glob.glob(f"{ex['pkg']}/../{ex['vid']}.worker*.log"): os.remove(f)
    return man


def export_wait_ex(ex):
    while any(f.endswith(".job.json") or ".claimed." in f for f in os.listdir(ex["ind"])):
        if any(p.poll() not in (None, 0) for p in ex["procs"]): raise RuntimeError("un processus d'export est mort")
        time.sleep(0.3)


def pkg_bytes_now(pkg):
    """Octets réels des fichiers .fe8 et .raw déjà écrits (les morceaux de manifeste ne sont pas comptés ici)."""
    return sum(os.path.getsize(os.path.join(pkg, f)) for f in os.listdir(pkg) if f.endswith(".fe8") or f.endswith(".raw"))


# ------------------------------------------------------------------------------------------------ quantification
def hist_chunked(U, chunk=1 << 24):
    """Histogramme des coquilles par morceaux (évite un transitoire FP64 de plusieurs Gio)."""
    V = U.reshape(-1, 8); h = None
    for c in range(0, V.shape[0], chunk):
        hc = fq.shell_hist(V[c:c + chunk].float()); h = hc if h is None else h + hc
    return h


def acc(kind, U, m, n, A, layer=None):
    h = hist_chunked(U)
    b = fq.bits_from_hist(h) + 16 * m
    A["bits"] += b; A["params"] += m * n
    k = A["bykind"].setdefault(kind, [0.0, 0]); k[0] += b; k[1] += m * n
    if layer is not None:
        kl = A["bylayer"].setdefault(f"{layer}.{kind}", [0.0, 0]); kl[0] += b; kl[1] += m * n
    return b


@torch.no_grad()
def q_dense(name, kind, W, H, mult, A, rtn=False, prep=None, layer=None, damp=0.01, row_div=None):
    """W : paramètre (modifié en place). LDLQ sur H (FP32/64 [n,n], normalisé) ou E8 au plus proche. Retourne la préparation LDL.
    row_div : (indices de lignes, facteur) -> pas de ces lignes divisé par le facteur (lignes plus fines, variante V4-spec)."""
    Wf = W.float(); m, n = Wf.shape
    r = fq.row_steps(Wf, mult)
    if row_div is not None:
        ids, fac = row_div; r[ids] = (r[ids] / fac).to(torch.float16).float().clamp_min(6e-8).to(torch.float16).float()
    if rtn or (H is None and prep is None):
        Q, _ = fq.quantize_rtn(Wf, r)
    else:
        if prep is None: prep = fq.ldl_prepare(H.double(), None, damp)
        Q, _, _ = fq.quantize_ldlq(Wf, None, r, damp=damp, prep=prep)
    U = torch.round(2.0 * Q / r[:, None])
    acc(kind, U, m, n, A, layer); emit([name], U, r)
    W.copy_(Q.to(W.dtype))
    return prep


@torch.no_grad()
def q_experts(i, which, P, G, N, mult, A, nmin, chunk=32, damp=0.01):
    """Quantifie les 256 experts d'une couche (gate_up_proj [E,1024,2048] ou down_proj [E,2048,512]) ; G [E,n,n] FP32 non normalisé,
    N [E] nombre de lignes. Sous le seuil n_min : E8 au plus proche au même multiplicateur."""
    E_, m, n = P.shape
    R = torch.stack([fq.row_steps(P[e].float(), mult) for e in range(E_)])
    Uall = torch.empty(E_, m, n, dtype=torch.int16, device=P.device)
    under = [e for e in range(E_) if int(N[e]) < nmin]; good = [e for e in range(E_) if int(N[e]) >= nmin]
    for e in under:
        Q, _ = fq.quantize_rtn(P[e].float(), R[e]); Uall[e] = torch.round(2.0 * Q / R[e][:, None]).to(torch.int16)
        P[e].copy_(Q.to(P.dtype))
    for c in range(0, len(good), chunk):
        es = good[c:c + chunk]
        Hc = G[es].double() / N[es].double()[:, None, None]
        U_, INV, MET = ldl_prepare_batched(Hc, damp); del Hc
        Wp = P[es].float() / R[es][:, :, None]
        Qp = ldlq_rows_batched(Wp, U_, INV, MET); del Wp, U_, INV, MET
        Uall[es] = torch.round(2.0 * Qp).to(torch.int16)
        P[es] = (Qp * R[es][:, :, None]).to(P.dtype); del Qp
    kind = "experts"
    h = hist_chunked(Uall); b = fq.bits_from_hist(h) + 16 * m * E_
    A["bits"] += b; A["params"] += E_ * m * n
    k = A["bykind"].setdefault(kind, [0.0, 0]); k[0] += b; k[1] += E_ * m * n
    kl = A["bylayer"].setdefault(f"{i}.experts", [0.0, 0]); kl[0] += b; kl[1] += E_ * m * n
    emit([f"layers.{i}.mlp.experts.{which}.{e}" for e in range(E_)], Uall, R)
    del Uall
    return under


# ------------------------------------------------------------------------------------------------ passe par couche
def _sqw(b0, b1):
    w = S.get("tokw")
    return None if w is None else w[b0:b1].reshape(-1, 1).cuda().sqrt()


def _gram_add(G, x, sw=None):
    x = x.reshape(-1, x.shape[-1]).float()
    if sw is not None: x = x * sw
    G.addmm_(x.T, x)


@torch.no_grad()
def _hc_stage(hc, H, name, spec, A, layer, bs):
    """Quantifie (si demandé) down puis up de la connexion hyper sur leurs entrées réelles, puis retourne le mélange [N,T,2048]."""
    N, T, D = H.shape; mu = spec["mult"].get("hc"); st = spec.get("hc_stride", 4)
    if mu is not None:
        G = torch.zeros(D, D, device="cuda"); n = 0
        for b in range(0, N, bs):
            hn = hc.hc_norm(H[b:b + bs])[:, (b // bs) % st::st]; sw = None
            if S.get("tokw") is not None: sw = S["tokw"][b:b + bs][:, (b // bs) % st::st].reshape(-1, 1).cuda().sqrt()
            _gram_add(G, hn, sw); n += hn.shape[0] * hn.shape[1]
        q_dense(name + ".input_mix_weight_down", "hc", hc.input_mix_weight_down.weight, G / n, mu, A, layer=layer); del G
        G2 = torch.zeros(hc.input_mix_weight_up.weight.shape[1], hc.input_mix_weight_up.weight.shape[1], device="cuda")
        for b in range(0, N, bs):
            z = F.silu(hc.input_mix_weight_down(hc.hc_norm(H[b:b + bs])) / hc.hc_count); _gram_add(G2, z, _sqw(b, b + bs))
        q_dense(name + ".input_mix_weight_up", "hc", hc.input_mix_weight_up.weight, G2 / (N * T), mu, A, layer=layer); del G2
    X = torch.empty(N, T, hc.hidden_size, dtype=H.dtype, device="cuda")
    for b in range(0, N, bs):
        o = hc(H[b:b + bs]); X[b:b + bs] = o[0] if isinstance(o, tuple) else o
    return X


@torch.no_grad()
def _inject(hc, H, b0, b1, y):
    """H[b0:b1] <- H + sortie du bloc × poids d'injection (calculés sur l'état AVANT injection, comme dans le modèle)."""
    h = H[b0:b1]
    w = 2 * torch.sigmoid(hc.block_inject_weight(hc.hc_norm(h)) / hc.hc_count)
    H[b0:b1] = h + (y.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)


@torch.no_grad()
def layer_pass(i, L, H, X, spec, A, cov, log=print):
    from transformers.masking_utils import create_compression_mask
    lm = S["lm"]; N, T, D = H.shape; bs = spec.get("bs", 16); mult = spec["mult"]; tm = {}; t0 = time.time()
    lin = L.layer_type == "linear_attention"; p = f"layers.{i}."
    # ---- PLE (couche 1) : la table lue est celle en place (professeur ou élève)
    if getattr(L, "ple", None) is not None:
        if mult.get("ple_proj") is not None:
            Gp = torch.zeros(2048, 2048, device="cuda")
            for b in range(0, N, bs): _gram_add(Gp, L.ple.ple_embedding(X[b:b + bs].cuda().long(), None), _sqw(b, b + bs))
            prep = q_dense(p + "ple.key_proj", "ple_proj", L.ple.key_proj.weight, Gp / (N * T), mult["ple_proj"], A, layer=i)
            q_dense(p + "ple.value_proj", "ple_proj", L.ple.value_proj.weight, None, mult["ple_proj"], A, prep=prep, layer=i); del Gp, prep
        for b in range(0, N, bs): H[b:b + bs] = H[b:b + bs] + L.ple(H[b:b + bs], X[b:b + bs].cuda().long(), None, conv_mask=None)
    tm["ple"] = time.time() - t0; t1 = time.time()
    # ---- moitié attention
    ahc = L.attn_hyper_connection
    Xa = _hc_stage(ahc, H, p + "attn_hyper_connection", spec, A, i, bs)
    Gin = torch.zeros(2048, 2048, device="cuda")
    for b in range(0, N, bs): _gram_add(Gin, Xa[b:b + bs], _sqw(b, b + bs))
    prep = fq.ldl_prepare((Gin / (N * T)).double(), None, spec.get("damp", 0.01)); del Gin
    if lin:
        blk = L.linear_attn; outp = blk.out_proj; fam = "deltanet"
        for k in ("in_proj_qkv", "in_proj_z"): q_dense(p + "linear_attn." + k, fam, getattr(blk, k).weight, None, mult[fam], A, prep=prep, layer=i)
    else:
        blk = L.self_attn; outp = blk.o_proj; fam = "qsa"
        for k in ("q_proj", "k_proj", "v_proj"): q_dense(p + "self_attn." + k, fam, getattr(blk, k).weight, None, mult[fam], A, prep=prep, layer=i)
        if mult.get("indexeur") is not None:
            q_dense(p + "self_attn.indexer.index_qk_proj", "indexeur", blk.indexer.index_qk_proj.weight, None, mult["indexeur"], A, prep=prep, layer=i)
    del prep
    tm["hc_a+in"] = time.time() - t1; t1 = time.time()
    O = torch.empty(N, T, outp.weight.shape[1], dtype=H.dtype, device="cuda"); Gout = torch.zeros(outp.weight.shape[1], outp.weight.shape[1], device="cuda")
    cur = {}
    def hook(m, args):
        O[cur["b"]:cur["b"] + args[0].shape[0]] = args[0]; _gram_add(Gout, args[0], _sqw(cur["b"], cur["b"] + args[0].shape[0]))
    hd = outp.register_forward_pre_hook(hook)
    try:
        for b in range(0, N, bs):
            cur["b"] = b; xa = Xa[b:b + bs]
            if lin: blk(xa, cache=None, attention_mask=None)
            else:
                pos = torch.arange(T, device="cuda").view(1, 1, -1).expand(3, xa.shape[0], -1)
                pe = lm.rotary_emb(xa, pos); cm = create_compression_mask(config=lm.config, inputs_embeds=xa, attention_mask=None, cache=None)
                blk(xa, pe, attention_mask=cm, cache=None)
    finally:
        hd.remove()
    del Xa
    q_dense(p + ("linear_attn.out_proj" if lin else "self_attn.o_proj"), fam, outp.weight, Gout / (N * T), mult[fam], A, layer=i); del Gout
    for b in range(0, N, bs): _inject(ahc, H, b, b + bs, outp(O[b:b + bs]))
    del O
    tm["bloc"] = time.time() - t1; t1 = time.time()
    # ---- moitié MoE
    mhc = L.mlp_hyper_connection; mlp = L.mlp; ex = mlp.experts
    Xm = _hc_stage(mhc, H, p + "mlp_hyper_connection", spec, A, i, bs)
    Xf = Xm.view(N * T, -1)
    idx = torch.empty(N * T, mlp.gate.top_k, dtype=torch.int16, device="cuda"); rw = torch.empty(N * T, mlp.gate.top_k, dtype=torch.float16, device="cuda") if spec.get("route_w") else None
    for b in range(0, N * T, 65536):
        _, sc, ind = mlp.gate(Xf[b:b + 65536]); idx[b:b + 65536] = ind.to(torch.int16)
        if rw is not None: rw[b:b + 65536] = sc.to(torch.float16)
    flat = idx.reshape(-1).long(); order = torch.argsort(flat, stable=True); tid = order // mlp.gate.top_k
    cnt = torch.bincount(flat, minlength=NE); cl = cnt.tolist(); del flat
    rwo = rw.reshape(-1)[order].float() if rw is not None else None
    tw = S["tokw"].reshape(-1).cuda() if S.get("tokw") is not None else None
    def rows_of(e, s):
        n = cl[e]; t = tid[s:s + n]; w = None
        if rwo is not None: w = rwo[s:s + n]
        if tw is not None: w = tw[t].sqrt() if w is None else w * tw[t].sqrt()
        return t, w
    G1 = torch.zeros(NE, 2048, 2048, device="cuda"); s = 0
    for e in range(NE):
        t, w = rows_of(e, s); s += cl[e]
        for c in range(0, t.numel(), 131072):
            x = Xf[t[c:c + 131072]].float()
            if w is not None: x = x * w[c:c + 131072, None]
            G1[e].addmm_(x.T, x)
    mu_e = mult["experts"] * float(spec.get("expert_layer_scale", {}).get(str(i), 1.0))          # allocation par profondeur (variantes V3)
    und1 = q_experts(i, "gate_up_proj", ex.gate_up_proj, G1, cnt, mu_e, A, spec.get("nmin_factor", 4) * 2048, damp=spec.get("damp", 0.01)); del G1
    Gs = torch.zeros(2048, 2048, device="cuda")
    for b in range(0, N, bs): _gram_add(Gs, Xm[b:b + bs], _sqw(b, b + bs))
    sh = mlp.shared_expert; prep = fq.ldl_prepare((Gs / (N * T)).double(), None, spec.get("damp", 0.01)); del Gs
    for k in ("gate_proj", "up_proj"): q_dense(p + "mlp.shared_expert." + k, "partage", getattr(sh, k).weight, None, mult["partage"], A, prep=prep, layer=i)
    del prep
    tm["hc_m+gate_up"] = time.time() - t1; t1 = time.time()
    G2 = torch.zeros(NE, 512, 512, device="cuda"); s = 0
    for e in range(NE):
        t, w = rows_of(e, s); s += cl[e]
        for c in range(0, t.numel(), 131072):
            gu = F.linear(Xf[t[c:c + 131072]], ex.gate_up_proj[e]); g, u = gu.chunk(2, dim=-1)
            hh = (ex.act_fn(g) * u).float()
            if w is not None: hh = hh * w[c:c + 131072, None]
            G2[e].addmm_(hh.T, hh)
    und2 = q_experts(i, "down_proj", ex.down_proj, G2, cnt, mu_e, A, spec.get("nmin_factor", 4) * 512, damp=spec.get("damp", 0.01)); del G2
    Gd = torch.zeros(512, 512, device="cuda")
    for b in range(0, N * T, 65536):
        x = Xf[b:b + 65536]; hh = (sh.act_fn(sh.gate_proj(x)) * sh.up_proj(x)).float()
        if tw is not None: hh = hh * tw[b:b + 65536].sqrt()[:, None]
        Gd.addmm_(hh.T, hh)
    q_dense(p + "mlp.shared_expert.down_proj", "partage", sh.down_proj.weight, Gd / (N * T), mult["partage"], A, layer=i); del Gd
    del idx, order, tid, rw, rwo
    for b in range(0, N, bs): _inject(mhc, H, b, b + bs, mlp(Xm[b:b + bs]))
    del Xm, Xf
    tm["down+sortie"] = time.time() - t1
    cov[str(i)] = dict(counts=cl, under_gate_up=und1, under_down=und2)
    return tm


def small_tensors(model, quantized_names):
    """Paramètres du cœur NON quantifiés (hors Vision et table PLE) : écrits bit à bit en BF16."""
    out = []
    for n, p in model.named_parameters():
        if n.startswith("model.visual") or "ngram_embedding" in n: continue
        k = n.replace("model.language_model.", "").replace(".weight", "") if n.endswith(".weight") else n.replace("model.language_model.", "")
        if k in quantized_names or n in quantized_names: continue
        if ".mlp.experts." in n: continue
        out.append((n, p))
    return out


@torch.no_grad()
def run_pass(vid, spec, X, log=print, stop_after=None, export=True):
    """Passe complète : embed (E8 au plus proche) -> 40 couches (layer_pass) -> connexion hyper finale -> tête (LDLQ sur le Gram des
    états finaux mélangés de l'élève). spec : dict(mult={famille: multiplicateur ou None = BF16}, bs, hc_stride, nmin_factor, damp,
    route_w, budget_bytes (optionnel : la tête absorbe l'écart), head_ratio)."""
    model = S["model"]; lm = S["lm"]; t0 = time.time(); N, T = X.shape; bs = spec.get("bs", 16); mult = spec["mult"]
    A = dict(bits=0.0, params=0, bykind={}, bylayer={}); cov = {}; times = {}
    torch.cuda.reset_peak_memory_stats()
    pkg = export_begin(vid) if export else None
    rd = (torch.tensor(spec["fine_rows"]["ids"], device="cuda"), spec["fine_rows"]["factor"]) if spec.get("fine_rows") else None
    q_dense("embed_tokens", "embed", lm.embed_tokens.weight, None, mult["embed"], A, rtn=True, row_div=rd)
    tmv = all_layers_to("cpu")
    H = torch.empty(N, T, 4 * lm.config.hidden_size, dtype=lm.embed_tokens.weight.dtype, device="cuda")
    for b in range(0, N, bs): H[b:b + bs] = lm.embed_tokens(X[b:b + bs].cuda().long()).repeat(1, 1, lm.config.hc_count)
    log(f"[{vid}] couches déchargées en {tmv:.0f}s ; états de calibration {tuple(H.shape)} = {H.numel() * 2 / 2**30:.1f} Gio sur le GPU")
    for i, L in enumerate(lm.layers):
        tl = time.time(); layer_to(L, "cuda")
        tm = layer_pass(i, L, H, X, spec, A, cov, log)
        layer_to(L, "cpu"); torch.cuda.empty_cache()
        times[str(i)] = dict(total=time.time() - tl, **tm)
        if i % 4 == 3 or i < 2:
            log(f"[{vid}] couche {i} ({L.layer_type[:6]}) {time.time() - tl:.0f}s {dict((k, round(v, 1)) for k, v in tm.items())} ; bpw idéal cumulé {A['bits'] / A['params']:.4f} ; "
                f"experts sous le seuil gate_up/down : {len(cov[str(i)]['under_gate_up'])}/{len(cov[str(i)]['under_down'])} ; pic {torch.cuda.max_memory_allocated() / 2**30:.1f} Gio ; {time.time() - t0:.0f}s")
        json.dump(dict(vid=vid, done_layers=i + 1, A=A, times=times, spec=spec), open(f"{PKG_ROOT}/{vid}.state.json", "w"))
        if stop_after is not None and i >= stop_after: break
    # connexion hyper finale + tête
    tf = time.time(); fhc = lm.hyper_connection_mixer
    Xf_ = _hc_stage(fhc, H, "hyper_connection_mixer", spec, A, None, bs); del H
    Gf = torch.zeros(2048, 2048, device="cuda")
    for b in range(0, N, bs): _gram_add(Gf, Xf_[b:b + bs], _sqw(b, b + bs))
    del Xf_; torch.cuda.empty_cache()
    mu_head = mult["tete"]; W = model.lm_head.weight
    if spec.get("budget_bytes") and export:
        export_wait(); used = pkg_bytes_now(pkg); rem = spec["budget_bytes"] - used - spec.get("reserve_bytes", 0)
        lo, hi = 0.004, 6.0; sel = W[::8].float(); hr = spec.get("head_ratio", 1.0)          # borne basse 0,004 : tête jusqu'à ~9 bpw (grandes tailles de la grille)
        for _ in range(24):
            mid = math.sqrt(lo * hi); b_ = hr * _rtn_bits_rows(sel, mid, 8.0) + 16 * W.shape[0] + 8 * 160
            if b_ / 8 > rem: lo = mid
            else: hi = mid
        mu_head = math.sqrt(lo * hi)
    q_dense("lm_head", "tete", W, Gf / (N * T), mu_head, A, row_div=rd); del Gf
    times["final+tete"] = time.time() - tf
    tmv2 = all_layers_to("cuda")
    info = dict(vid=vid, spec=spec, mult_head=mu_head, ideal_bpw=A["bits"] / A["params"], ideal_bykind={k: v[0] / v[1] for k, v in A["bykind"].items()},
                ideal_bits_bykind={k: v[0] for k, v in A["bykind"].items()}, params_bykind={k: v[1] for k, v in A["bykind"].items()},
                params_e8=A["params"], seconds=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2**30, cal_docs=N, cal_tokens=N * T,
                under_threshold={k: dict(gate_up=len(v["under_gate_up"]), down=len(v["under_down"])) for k, v in cov.items() if v["under_gate_up"] or v["under_down"]})
    if export:
        sys.path.insert(0, CODEC); import package_v2
        qn = set()          # noms des paramètres quantifiés (pour écrire les autres bit à bit)
        qn.add("model.language_model.embed_tokens.weight"); qn.add("lm_head.weight")
        for i, L in enumerate(lm.layers):
            for name, Wp, fam in layer_matrices(i, L):
                if mult.get(fam) is not None: qn.add("model.language_model." + name + ".weight")
        if mult.get("hc") is not None:
            qn.add("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"); qn.add("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")
        sb = 0; sn = 0
        for n, p_ in model.named_parameters():
            if n.startswith("model.visual") or "ngram_embedding" in n or ".mlp.experts." in n or n in qn: continue
            sb += package_v2.add_raw(pkg, "raw.bf16." + n, p_.detach().to(torch.bfloat16).cpu().view(torch.int16).numpy().view(np.uint16)); sn += p_.numel()
        man = export_end()
        e8b = sum(v["bytes"] for k, v in man.items() if v["kind"] == "e8"); rawb = sum(v["bytes"] for k, v in man.items() if v["kind"] == "raw")
        info.update(text_bytes_real=e8b + rawb, e8_bytes_real=e8b, small_bytes=rawb, small_params=sn, files=len(man), real_bpw_e8=8 * e8b / A["params"])
    json.dump(dict(info=info, coverage=cov, times=times, bylayer={k: v[0] / v[1] for k, v in A["bylayer"].items()}), open(f"{PKG_ROOT}/{vid}.pass.json", "w"))
    log(f"[{vid}] passe terminée en {info['seconds']:.0f}s (retour des couches sur le GPU {tmv2:.0f}s) ; bpw idéal E8 {info['ideal_bpw']:.4f} ; "
        + (f"octets réels du texte {info['text_bytes_real']} (E8 {info['e8_bytes_real']}, bruts {info['small_bytes']}) ; " if export else "") + f"pic {info['peak_gib']:.1f} Gio")
    return info, cov


# ------------------------------------------------------------------------------------------------ relecture d'un paquet
@torch.no_grad()
def verify_package(pkg, log=print, workers=11):
    """Relit TOUS les fichiers .fe8 du paquet (SHA-256, décodage) et compare les poids décodés, arrondis en BF16, aux poids
    actuellement dans le modèle (l'élève qui vient d'être évalué). Retourne (nombre de matrices, nombre de différences)."""
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, CODEC); import package, package_v2
    model = S["model"]; lm = S["lm"]; man = package.load_manifest(pkg); t0 = time.time()
    P = dict(model.named_parameters()); groups = []
    for name in sorted(k for k, v in man.items() if v["kind"] == "e8" and ".mlp.experts." not in k and not k.startswith("mtp.") and not k.startswith("visual.") and not k.startswith("ple_table.")):
        groups.append(([name], None))
    for i in range(len(lm.layers)):
        for which in ("gate_up_proj", "down_proj"):
            names = [f"layers.{i}.mlp.experts.{which}.{e}" for e in range(NE)]
            if names[0] in man: groups.append((names, (i, which)))
    tmp = f"{SHM}/verify_{os.path.basename(pkg)}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    bad = 0; nmat = 0
    with ProcessPoolExecutor(workers) as ex:
        jobs = [(pkg, names, f"{tmp}/{k:05d}") for k, (names, _) in enumerate(groups)]
        for (names, key), out in zip(groups, ex.map(package_v2.decode_group, jobs, chunksize=1)):
            U = torch.from_numpy(np.load(out + ".U.npy")).cuda().float(); st = torch.from_numpy(np.load(out + ".s.npy").astype(np.float32)).cuda()
            Wd = (U * (st[:, :, None] / 2)).to(torch.bfloat16)
            if key is None:
                n = names[0]; pn = "lm_head.weight" if n == "lm_head" else "model.language_model." + n + ".weight"
                ref = P[pn]
                if not torch.equal(Wd[0], ref): bad += 1
            else:
                ref = getattr(lm.layers[key[0]].mlp.experts, key[1])
                if not torch.equal(Wd, ref): bad += int((Wd != ref).flatten(1).any(1).sum())
            nmat += len(names); os.remove(out + ".U.npy"); os.remove(out + ".s.npy")
    shutil.rmtree(tmp, ignore_errors=True)
    rawbad = 0; nraw = 0
    for k, v in man.items():
        if v["kind"] != "raw" or not k.startswith("raw.bf16."): continue
        pn = k[len("raw.bf16."):]
        if pn not in P: continue
        a = torch.from_numpy(package.read_raw(pkg, k).view(np.int16)).view(torch.bfloat16)
        if not torch.equal(a.to(P[pn].device).reshape(P[pn].shape), P[pn].to(torch.bfloat16)): rawbad += 1
        nraw += 1
    log(f"[relecture {os.path.basename(pkg)}] {nmat} matrices E8 décodées, {bad} différentes des poids évalués ; {nraw} petits tenseurs, {rawbad} différents ; {time.time() - t0:.0f}s")
    return dict(e8_matrices=nmat, e8_mismatch=bad, raw_tensors=nraw, raw_mismatch=rawbad, seconds=time.time() - t0)
