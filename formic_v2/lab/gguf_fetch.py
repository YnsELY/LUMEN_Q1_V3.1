"""Formic V2 — téléchargement d'un GGUF concurrent (autorisé par l'opérateur le 05/12/2026, liste « mixte »), sans jeton, révision figée.
Usage : python -B gguf_fetch.py <dépôt> <révision> <fichier> [<fichier> ...]   -> /workspace/work_v2/gguf/<auteur>/<fichier>
Écrit <fichier>.prov.json : taille, SHA-256 calculé, SHA-256 annoncé par le Hub, durée."""
import os, sys, json, time, hashlib
for k in ("HF_HUB_OFFLINE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"): os.environ.pop(k, None)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"; os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
from huggingface_hub import hf_hub_download, HfApi
repo, rev, files = sys.argv[1], sys.argv[2], sys.argv[3:]
dst = "/workspace/work_v2/gguf/" + repo.split("/")[0]; os.makedirs(dst, exist_ok=True)
meta = {s.rfilename: s for s in HfApi(token=False).model_info(repo, revision=rev, files_metadata=True).siblings}
for fn in files:
    t = time.time(); p = hf_hub_download(repo, fn, revision=rev, local_dir=dst, token=False); dt = time.time() - t
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 26)
            if not b: break
            h.update(b)
    want = meta[fn].lfs.sha256 if meta[fn].lfs else None; sz = os.path.getsize(p)
    json.dump(dict(repo=repo, revision=rev, file=fn, bytes=sz, sha256=h.hexdigest(), sha256_hub=want, ok=(want is None or want == h.hexdigest()), seconds_download=dt,
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(p + ".prov.json", "w"), indent=1)
    print(f"{fn} : {sz/1e9:.2f} Go en {dt:.0f}s ({sz/1e6/max(dt,1e-9):.0f} Mo/s) ; SHA-256 {'conforme' if want == h.hexdigest() else 'NON VÉRIFIÉ' if want is None else 'DIFFÉRENT'}", flush=True)
