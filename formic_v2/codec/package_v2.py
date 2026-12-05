"""Formic V2 — export par lots vers le codec FE8 (dérivé de formic_inkling/codec/package.py : write_tensor, encode_worker_loop).

Différences avec package.py (imposées par l'échelle : 20 480 matrices d'experts) :
  * un job d'export porte plusieurs matrices empilées (U [E, m, n] int8/int16, steps [E, m] fp16, names [E]) ; chaque matrice
    reste codée dans SON fichier .fe8 (format FE8 inchangé, un fichier par matrice) ;
  * le manifeste n'est plus réécrit à chaque matrice : chaque processus ajoute ses entrées à manifest.part.<pid>.jsonl et
    `finalize` les fusionne dans manifest.json (même format que package.py : `package.py verify` reste valable).
CLI : python package_v2.py worker <in_dir> <pkg_dir>
"""
import hashlib, json, os, sys, time, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fcodec, package


def _entry(pkg_dir, name, U, steps):
    blob = fcodec.encode_matrix(U, steps, None)
    fn = package.sanitize(name) + ".fe8"
    tmp = os.path.join(pkg_dir, fn + ".tmp.%d" % os.getpid())
    with open(tmp, "wb") as f: f.write(blob)
    os.replace(tmp, os.path.join(pkg_dir, fn))
    info = fcodec.blob_info(blob)
    return dict(name=name, file=fn, bytes=len(blob), shape=[info["m"], info["n"]], kind="e8", mode=info["mode"], sha256=hashlib.sha256(blob).hexdigest())


def worker(in_dir, pkg_dir, poll=0.2):
    pid = os.getpid(); done = 0; part = os.path.join(pkg_dir, "manifest.part.%d.jsonl" % pid)
    os.makedirs(pkg_dir, exist_ok=True)
    while True:
        cands = sorted(f for f in os.listdir(in_dir) if f.endswith(".job.json"))
        if not cands:
            if os.path.exists(os.path.join(in_dir, "_END")):
                print(f"[worker {pid}] END, {done} matrices", flush=True); return done
            time.sleep(poll); continue
        for f in cands:
            src = os.path.join(in_dir, f); claimed = src + ".claimed.%d" % pid
            try: os.rename(src, claimed)
            except FileNotFoundError: continue
            job = json.load(open(claimed)); t0 = time.time()
            U = np.load(os.path.join(in_dir, job["U"]), mmap_mode="r"); st = np.load(os.path.join(in_dir, job["steps"]))
            if U.ndim == 2: U = U[None]; st = st[None]
            nw = 0
            with open(part, "a") as pf:
                for e, name in enumerate(job["names"]):
                    ent = _entry(pkg_dir, name, np.ascontiguousarray(U[e]), st[e]); pf.write(json.dumps(ent) + "\n"); nw += U[e].size; done += 1
            del U
            os.remove(os.path.join(in_dir, job["U"])); os.remove(os.path.join(in_dir, job["steps"])); os.remove(claimed)
            print(f"[worker {pid}] {job['names'][0]} (+{len(job['names']) - 1}) : {nw / max(time.time() - t0, 1e-9) / 1e6:.1f} Mpoids/s", flush=True)


def add_raw(pkg_dir, name, array):
    """Petit tenseur brut (format .raw de package.py), entrée ajoutée au manifeste par morceaux."""
    import struct, zlib
    a = np.ascontiguousarray(array)
    dt = a.dtype.str.encode()
    body = struct.pack("<B", len(dt)) + dt + struct.pack("<B", a.ndim) + struct.pack(f"<{a.ndim}Q", *a.shape) + a.tobytes()
    data = package.RAW_MAGIC + struct.pack("<I", zlib.crc32(body)) + body
    fn = package.sanitize(name) + ".raw"
    with open(os.path.join(pkg_dir, fn), "wb") as f: f.write(data)
    ent = dict(name=name, file=fn, bytes=len(data), shape=list(a.shape), kind="raw", dtype=a.dtype.str, sha256=hashlib.sha256(data).hexdigest())
    with open(os.path.join(pkg_dir, "manifest.part.%d.jsonl" % os.getpid()), "a") as pf: pf.write(json.dumps(ent) + "\n")
    return len(data)


def finalize(pkg_dir):
    """Fusionne les morceaux dans manifest.json (format de package.py) et retourne le manifeste."""
    man = package.load_manifest(pkg_dir)
    for p in sorted(glob.glob(os.path.join(pkg_dir, "manifest.part.*.jsonl"))):
        for l in open(p):
            e = json.loads(l); man[e.pop("name")] = e
        os.remove(p)
    with open(os.path.join(pkg_dir, package.MANIFEST), "w") as f: json.dump(man, f, indent=0, sort_keys=True)
    return man


def decode_group(args):
    """Décode un groupe de matrices (pour la relecture) : retourne le chemin d'un .npy int16 [E, m, n] et les pas."""
    pkg_dir, names, out = args
    man = package.load_manifest(pkg_dir); Us = []; Ss = []
    for n in names:
        e = man[n]; data = open(os.path.join(pkg_dir, e["file"]), "rb").read()
        if hashlib.sha256(data).hexdigest() != e["sha256"]: raise ValueError("sha256 " + n)
        U, st, _ = fcodec.decode_matrix(data); Us.append(U.astype(np.int16) if np.abs(U).max() < 32768 else U); Ss.append(st)
    np.save(out + ".U.npy", np.stack(Us)); np.save(out + ".s.npy", np.stack(Ss))
    return out


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "worker": worker(sys.argv[2], sys.argv[3])
    else: print(__doc__); sys.exit(2)
