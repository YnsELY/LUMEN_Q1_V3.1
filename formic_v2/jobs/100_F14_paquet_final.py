SIZE_GB = 14.0; VID = 'F14'
# Formic V2 — PAQUET FINAL : recette R gelée, cœur de 14 Go (choix de l'opérateur, 05/12 ~08:40 UTC). Même passe que le point R14 de
# la grille (jobs/034_R14.py, dérivé de jobs/030_R_template.py), mais le paquet est CONSERVÉ et complété : table PLE à 4 bits, bloc MTP
# à 4 bpw, tour Vision à 5 bpw (fichiers FE8 réels, relus ; code de jobs/005_fixed_blocks.py). Mesures : P-Q sélection et confirmation,
# relecture du paquet, appels d'outil, acceptation MTP avec l'élève. Contrôle : fichiers identiques (SHA-256) à ceux du point R14.
import os, sys, json, time, math, importlib, shutil, torch, numpy as np
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C, q4_mtp as M, formic_q as fq, q4_model
for m in (E, Q, P, C, M): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; D = "/workspace/work_v2/data"; lm = model.model.language_model
Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
REC = json.load(open(RES + "/recette_R.json")); ref = json.load(open(RES + "/budget_reference.json"))
X = torch.load(f"{D}/{REC['cal']}.pt"); tokw = None
if REC.get("tokw"):
    L = torch.load(f"{D}/{REC['cal']}_lab.pt"); lab = L["lab"].long(); known = L["known"][:, None].expand_as(lab); tokw = torch.ones(lab.shape, dtype=torch.float32)
    for s_ in REC["tokw"]["segments"]: tokw[(lab == s_) & known] = REC["tokw"]["weight"]
core = SIZE_GB * 1e9
spec = C.make_spec(model, core, REC["rel"], ratio=ref["ratios"], absorb=True, extra=REC.get("extra") or {})
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print(VID, ": cœur visé %.3f Go ; calibration %s %s ; multiplicateurs" % (core / 1e9, REC["cal"], tuple(X.shape)), {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()})
out, per = C.run_variant(VID, spec, X, model, tok, ple=ple, conf=True, toolcalls=True, tokw=tokw, keep_pkg=True)
FIN = dict(vid=VID, core_bytes_real=out["info"]["core_bytes_real"], text_bytes_real=out["info"]["text_bytes_real"], reread=out.get("reread"), erreurs={})
PF = RES + f"/paquet_final_{VID}.json"
def save(): json.dump(FIN, open(PF, "w"), indent=1, ensure_ascii=False)
save()

# --- 1. identité avec le point R14 de la grille (mêmes fichiers, mêmes SHA-256)
try:
    a = json.load(open(RES + "/manifests/manifest_R14.json")); b = json.load(open(RES + f"/manifests/manifest_{VID}.json"))
    diff = [k for k in sorted(set(a) | set(b)) if a.get(k, {}).get("sha256") != b.get(k, {}).get("sha256")]
    FIN["identite_R14"] = dict(fichiers_R14=len(a), fichiers=len(b), differents=len(diff), exemples=diff[:10], octets_R14=sum(v["bytes"] for v in a.values()), octets=sum(v["bytes"] for v in b.values()))
    print(f"[{VID}] identité avec R14 : {len(b)} fichiers, {len(diff)} SHA-256 différents ; octets {FIN['identite_R14']['octets']} contre {FIN['identite_R14']['octets_R14']}")
except Exception as e:
    FIN["erreurs"]["identite"] = repr(e)[:300]; print("identité :", repr(e)[:300])
save()

# --- 2. acceptation du MTP à 4 bpw avec l'élève (mesurée ; le point R14 de la grille n'avait qu'une valeur interpolée)
try:
    pr = M.make_prompts(tok); r = M.measure(model, tok, pr, quant_mtp=True)
    acc = json.load(open(RES + "/mtp_acceptance.json")); acc[VID] = r; json.dump(acc, open(RES + "/mtp_acceptance.json", "w"), indent=1)
    FIN["mtp_acceptance"] = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
    print(f"[{VID}] acceptation MTP :", FIN["mtp_acceptance"])
except Exception as e:
    FIN["erreurs"]["mtp_acceptance"] = repr(e)[:300]; print("acceptation MTP :", repr(e)[:300])
save()

# --- 3. table PLE à 4 bits : fichiers FE8 réels, relecture d'un fragment sur 8
try:
    t = time.time(); pdir = f"{Q.PKG_ROOT}/{VID}_ple4b"; shutil.rmtree(pdir, ignore_errors=True)
    nb = P.export(lm, ple[0], ple[1], pdir)
    sys.path.insert(0, Q.CODEC); import package; bad = 0; lus = 0
    for s_ in list(range(0, 128, 8)) + [127]:
        U, st, _ = package.read_tensor(pdir, f"ple_table.shard_{s_}")
        dec = (torch.from_numpy(U).float() * (float(st[0]) / 2)).view(-1, 128).to(torch.bfloat16)
        x = P.emb(lm).weight[s_ * P.SHARD_ROWS:(s_ + 1) * P.SHARD_ROWS].cuda().float(); q = P.quant_rows(x, ple[0], ple[1])[2].to(torch.bfloat16).cpu(); bad += int(not torch.equal(dec, q)); lus += 1
    shutil.copy(pdir + "/manifest.json", f"{RES}/manifests/manifest_{VID}_ple4b.json")
    FIN["ple"] = dict(mode=ple[0], val=ple[1], real_bytes=nb, real_bpw=8 * nb / (160003584 * 128), fragments_relus=lus, reread_mismatch=bad, seconds=time.time() - t, dir=pdir)
    print(f"[{VID}] table PLE : {nb} octets réels ({8 * nb / (160003584 * 128):.4f} bpw), {lus} fragments relus, {bad} différence(s) ; {time.time() - t:.0f}s")
except Exception as e:
    FIN["erreurs"]["ple"] = repr(e)[:300]; print("table PLE :", repr(e)[:300])
save()

# --- 4. blocs à recette fixe : MTP (4 bpw) et Vision (5 bpw), E8 au plus proche — code de jobs/005_fixed_blocks.py
try:
    from safetensors import safe_open
    idx = q4_model._index()
    SH = {k: tuple(v["shape"]) for k, v in json.load(open(RES + "/checkpoint_headers_qwen4.json"))["tensors"].items()}
    def get(name):
        with safe_open(os.path.join(q4_model.MODEL_DIR, idx[name]), "pt") as f: return f.get_tensor(name)
    def rows2d(w):
        if w.dim() == 3: return w.reshape(-1, w.shape[-1])
        if w.dim() == 5: return w.reshape(w.shape[0], -1)
        return w
    def run_block(vid, names, target_bpw, prefix):
        sys.path.insert(0, Q.CODEC); import package_v2, package
        big = [n for n in names if (lambda s: len(s) >= 2 and math.prod(s) >= 2 ** 20 and s[-1] % 8 == 0 and not n.endswith("mlp.gate.weight"))(SH[n])]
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
        bad = 0
        for n in big:
            w0 = dec[n]
            if w0.dim() == 3:
                for e in range(0, w0.shape[0], 17):
                    U, st, _ = package.read_tensor(pkg, f"{n}.{e}"); wd = (torch.from_numpy(U).float() * (torch.from_numpy(st.astype(np.float32))[:, None] / 2)).to(torch.bfloat16); bad += int(not torch.equal(wd, w0[e]))
            else:
                U, st, _ = package.read_tensor(pkg, n); wd = (torch.from_numpy(U).float() * (torch.from_numpy(st.astype(np.float32))[:, None] / 2)).to(torch.bfloat16); bad += int(not torch.equal(wd, rows2d(w0)))
        tot = sum(v["bytes"] for v in man.values())
        info = dict(vid=vid, multiplier=mu, target_bpw=target_bpw, e8_params=A["params"], ideal_bpw=A["bits"] / A["params"], e8_bytes_real=e8b, real_bpw=8 * e8b / A["params"], small_params=sp, small_bytes=sb,
                    total_bytes=tot, files=len(man), reread_mismatch=bad, seconds=time.time() - t0, e8_tensors=len(big), raw_tensors=len(small), dir=pkg)
        print(vid, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in info.items()})
        shutil.copy(pkg + "/manifest.json", f"{RES}/manifests/manifest_{vid}.json")
        return info
    FIN["mtp"] = run_block(f"{VID}_mtp", sorted(k for k in SH if k.startswith("mtp.")), 4.0, "mtp")
    FIN["vision"] = run_block(f"{VID}_vision", sorted(k for k in SH if k.startswith("model.visual.")), 5.0, "vision")
    old = json.load(open(RES + "/fixed_blocks.json"))
    FIN["blocs_identiques_a_005"] = dict(mtp=old["mtp"]["total_bytes"] == FIN["mtp"]["total_bytes"], vision=old["vision"]["total_bytes"] == FIN["vision"]["total_bytes"])
except Exception as e:
    import traceback; traceback.print_exc()
    FIN["erreurs"]["blocs_fixes"] = repr(e)[:300]
FIN["core_dir"] = f"{Q.PKG_ROOT}/{VID}"; FIN["fin_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save(); print(f"[{VID}] paquet final : résumé dans {PF} ; erreurs : {FIN['erreurs'] or 'aucune'}")
