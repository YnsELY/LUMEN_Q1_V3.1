# Formic V2 — blocs à recette fixe : MTP (E8 au plus proche, 4 bpw visés) et Vision (E8 au plus proche, 5 bpw visés), comme F1 / V1.5
# (dérivé de formic_inkling/lab/ink_package.py : package_vision, package_mtp). Fichiers FE8 réels, relus ; octets consignés.
import os, sys, json, time, math, importlib, shutil, struct, torch, numpy as np
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_quant as Q, formic_q as fq, q4_model
importlib.reload(Q); Q.init(model)
from safetensors import safe_open
RES = "/workspace/LUMEN_Q1_V3.1/formic_v2/results"; idx = q4_model._index(); out = {}
def get(name):
    with safe_open(os.path.join(q4_model.MODEL_DIR, idx[name]), "pt") as f: return f.get_tensor(name)
def rows2d(w):
    if w.dim() == 3: return w.reshape(-1, w.shape[-1])
    if w.dim() == 5: return w.reshape(w.shape[0], -1)
    return w
def run_block(vid, names, target_bpw, prefix):
    sys.path.insert(0, Q.CODEC); import package_v2, package
    big = [n for n in names if (lambda s: len(s) >= 2 and math.prod(s) >= 2 ** 20 and s[-1] % 8 == 0 and not n.endswith("mlp.gate.weight"))(tuple(get(n).shape) if False else SH[n])]
    small = [n for n in names if n not in big]
    def bits(mu):
        b = 0.0; p = 0
        for n in big:
            w = rows2d(get(n).cuda().float()); sel = w[::16] if w.shape[0] >= 64 else w
            r = fq.row_steps(sel, mu); _, h = fq.quantize_rtn(sel, r); b += fq.bits_from_hist(h) * (w.shape[0] / sel.shape[0]) + 16 * w.shape[0]; p += w.numel()
        return b / p
    lo, hi = 0.05, 4.0
    for _ in range(14):
        mid = math.sqrt(lo * hi)
        if bits(mid) > target_bpw: lo = mid
        else: hi = mid
    mu = math.sqrt(lo * hi); pkg = Q.export_begin(vid); A = dict(bits=0.0, params=0, bykind={}, bylayer={}); t0 = time.time(); dec = {}
    for n in big:
        w0 = get(n); w = rows2d(w0.cuda().float()); r = fq.row_steps(w, mu); Qd, _ = fq.quantize_rtn(w, r); U = torch.round(2.0 * Qd / r[:, None])
        Q.acc(prefix, U, w.shape[0], w.shape[1], A)
        if w0.dim() == 3: Q.emit([f"{n}.{e}" for e in range(w0.shape[0])], U.view(w0.shape), r.view(w0.shape[0], -1))
        else: Q.emit([n], U, r)
        dec[n] = Qd.to(torch.bfloat16).view(w0.shape).cpu()
    sb = 0; sp = 0
    for n in small:
        w = get(n); a = w.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16) if w.dtype.is_floating_point else w.numpy()
        sb += package_v2.add_raw(pkg, "raw." + n, a); sp += w.numel()
    man = Q.export_end(); e8b = sum(v["bytes"] for v in man.values() if v["kind"] == "e8")
    # relecture : chaque fichier FE8 décodé = poids quantifiés
    bad = 0
    for n in big:
        w0 = dec[n]
        if w0.dim() == 3:
            for e in range(0, w0.shape[0], 17):
                U, st, _ = package.read_tensor(pkg, f"{n}.{e}"); wd = (torch.from_numpy(U).float() * (torch.from_numpy(st.astype(np.float32))[:, None] / 2)).to(torch.bfloat16); bad += int(not torch.equal(wd, w0[e]))
        else:
            U, st, _ = package.read_tensor(pkg, n); wd = (torch.from_numpy(U).float() * (torch.from_numpy(st.astype(np.float32))[:, None] / 2)).to(torch.bfloat16); bad += int(not torch.equal(wd, rows2d(w0)))
        if bad and not locals().get('_said'): print('   première différence :', n); _said = True
    tot = sum(v["bytes"] for v in man.values())
    info = dict(vid=vid, multiplier=mu, target_bpw=target_bpw, e8_params=A["params"], ideal_bpw=A["bits"] / A["params"], e8_bytes_real=e8b, real_bpw=8 * e8b / A["params"], small_params=sp, small_bytes=sb,
                total_bytes=tot, files=len(man), reread_mismatch=bad, seconds=time.time() - t0, e8_tensors=len(big), raw_tensors=len(small))
    print(vid, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in info.items()})
    return info, dec
SH = {k: tuple(v["shape"]) for k, v in json.load(open(RES + "/checkpoint_headers_qwen4.json"))["tensors"].items()}
mtp = sorted(k for k in SH if k.startswith("mtp.")); vis = sorted(k for k in SH if k.startswith("model.visual."))
out["mtp"], _ = run_block("fixed_mtp", mtp, 4.0, "mtp")
out["vision"], vdec = run_block("fixed_vision", vis, 5.0, "vision")
torch.save(vdec, "/workspace/work_v2/data/vision_quant_weights.pt")
json.dump(out, open(RES + "/fixed_blocks.json", "w"), indent=1)
