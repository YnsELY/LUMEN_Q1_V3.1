"""Formic V2 — table PLE (20,48 Mds de poids, 160 003 584 lignes × 128) : quantification E8 au plus proche SANS rétroaction.
Nouveau fichier (la recette « E8 au plus proche » est celle de `embed` dans F1 / V1.5 : fq.quantize_rtn).

La table n'est pas une matrice lue en entier : chaque jeton en lit 16 lignes de 128 (8 têtes bigramme + 8 têtes trigramme).
  * Quantification À LA VOLÉE : un crochet sur l'Embedding remplace les lignes lues par leur version quantifiée-décodée. C'est une
    fonction déterministe de la ligne : le résultat est identique à celui d'une table entièrement quantifiée, sans copie de 41 Go.
  * Règles de pas étudiées :
      « ligne »  : un pas FP16 par ligne = multiplicateur × RMS de la ligne (règle LUMEN ; 16 bits de pas pour 128 poids = 0,125 bpw) ;
      « global » : un seul pas FP16 pour toute la table (précision absolue uniforme ; les lignes de faible norme coûtent peu).
  * Octets : histogramme des coquilles sur TOUTE la table (un passage par morceaux sur le GPU) ; fichiers FE8 réels par fragment
    (`export`), un fichier par fragment du checkpoint (128 fragments de 1 250 028 lignes).
"""
import os, sys, json, time, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import formic_q as fq

S = globals().get("S") or {}
SHARD_ROWS = 1250028


def emb(lm): return lm.layers[1].ple.ple_embedding.ngram_embedding


@torch.no_grad()
def quant_rows(x, mode, val):
    """x [n,128] FP32 (GPU) -> (codes doublés [n,16,8], pas [n] ou scalaire, lignes décodées FP32)."""
    if mode == "ligne": r = fq.row_steps(x, val)[:, None]
    else: r = torch.tensor(val, device=x.device).to(torch.float16).float().view(1, 1)
    u = fq.e8_nearest((x / r).view(x.shape[0], 16, 8))
    return u, r, (u.view(x.shape[0], 128) * 0.5) * r


def install(lm, mode, val):
    """Active la table quantifiée à la volée ; retourne la poignée du crochet (remove() pour revenir au professeur)."""
    def hook(m, inp, out):
        sh = out.shape; x = out.reshape(-1, 128).cuda().float()
        return quant_rows(x, mode, val)[2].to(out.dtype).view(sh)
    uninstall(); S["hook"] = emb(lm).register_forward_hook(hook); S["cfg"] = (mode, val)
    return S["hook"]


def uninstall():
    if S.get("hook") is not None: S["hook"].remove()
    S["hook"] = None; S["cfg"] = None


@torch.no_grad()
def table_bits(lm, mode, val, stride=1, chunk=2_000_000):
    """Bits idéaux de la table entière (ou d'une ligne sur `stride`) : codes + pas (16 bits par ligne en mode « ligne »)."""
    W = emb(lm).weight; n = W.shape[0]; hist = None; se = 0.0; s2 = 0.0; rows = 0
    for b in range(0, n, chunk * stride):
        x = W[b:b + chunk * stride:stride].cuda().float() if stride > 1 else W[b:b + chunk].cuda().float()
        u, r, q = quant_rows(x, mode, val)
        h = fq.shell_hist(u.view(-1, 8)); hist = h if hist is None else hist + h
        se += float(((x - q) ** 2).sum().double()); s2 += float((x ** 2).sum().double()); rows += x.shape[0]; del x, u, q
    bits = fq.bits_from_hist(hist) + (16 * rows if mode == "ligne" else 16 * 128)
    return dict(mode=mode, val=val, rows_measured=rows, bpw=bits / (rows * 128), rel_mse=se / s2, zero_vec_share=float(hist[0] / hist.sum()),
                total_bytes_est=bits / (rows * 128) * n * 128 / 8)


def solve(lm, mode, target_bpw, stride=97, iters=18):
    """Multiplicateur (mode ligne) ou pas absolu (mode global) qui donne `target_bpw` bits par poids, pas compris (échantillon de lignes)."""
    lo, hi = (0.02, 8.0) if mode == "ligne" else (1e-5, 0.5)
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if table_bits(lm, mode, mid, stride=stride)["bpw"] > target_bpw: lo = mid
        else: hi = mid
    v = math.sqrt(lo * hi)
    return float(torch.tensor(v).to(torch.float16)) if mode == "global" else v


@torch.no_grad()
def export(lm, mode, val, pkg, log=print, workers=11):
    """Écrit la table en fichiers FE8 réels (un par fragment de 1 250 028 lignes). Mode « ligne » : matrice [lignes, 128] ; mode
    « global » : matrice [1, lignes × 128] (un seul pas par fragment, le même pour tous). Retourne les octets réels."""
    import subprocess, shutil
    CODEC = "/workspace/LUMEN_Q1_V3.1/formic_v2/codec"; sys.path.insert(0, CODEC); import package_v2
    ind = "/dev/shm/formic_v2_export/ple_" + os.path.basename(pkg); shutil.rmtree(ind, ignore_errors=True); os.makedirs(ind); os.makedirs(pkg, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    procs = [subprocess.Popen([sys.executable, "-I", "-B", CODEC + "/package_v2.py", "worker", ind, pkg], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT) for _ in range(workers)]
    W = emb(lm).weight; n = W.shape[0]; t0 = time.time(); k = 0
    for s in range(n // SHARD_ROWS):
        x = W[s * SHARD_ROWS:(s + 1) * SHARD_ROWS].cuda().float(); u, r, _ = quant_rows(x, mode, val)
        U = u.view(SHARD_ROWS, 128)
        if mode == "global": U = U.reshape(1, -1); st = r.view(1).to(torch.float16)
        else: st = r.view(-1).to(torch.float16)
        a = float(U.abs().max()); base = "%06d" % k; k += 1
        np.save(os.path.join(ind, base + ".U.npy"), U.to(torch.int8 if a <= 127 else torch.int16).cpu().numpy()); np.save(os.path.join(ind, base + ".s.npy"), st.cpu().numpy())
        json.dump(dict(U=base + ".U.npy", steps=base + ".s.npy", names=[f"ple_table.shard_{s}"]), open(os.path.join(ind, base + ".tmp"), "w")); os.replace(os.path.join(ind, base + ".tmp"), os.path.join(ind, base + ".job.json"))
        while len([f for f in os.listdir(ind) if f.endswith(".job.json")]) > 24: time.sleep(0.2)
    while any(f.endswith(".job.json") or ".claimed." in f for f in os.listdir(ind)): time.sleep(0.3)
    open(ind + "/_END", "w").write("end")
    for p in procs: p.wait()
    man = package_v2.finalize(pkg); shutil.rmtree(ind, ignore_errors=True)
    nb = sum(v["bytes"] for kk, v in man.items() if kk.startswith("ple_table."))
    log("[ple.export] %s val=%.6g : %d fragments, %d octets réels (%.4f bpw), %.0fs" % (mode, val, n // SHARD_ROWS, nb, 8 * nb / (n * 128), time.time() - t0))
    return nb
