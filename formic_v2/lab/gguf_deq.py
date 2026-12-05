"""Formic V2 — déquantification d'un lot de tenseurs GGUF sur CPU, en parallèle, avec l'implémentation de référence (paquet `gguf`
de llama.cpp, installé à part dans /workspace/work_v2/pydeps, hors du venv du projet).
Usage : python -B gguf_deq.py <spec.json>
  spec = {"out": dossier, "nproc": n, "tasks": [{"file", "offset" (absolu), "nbytes", "qtype", "n" (poids), "name"}]}
Chaque tâche écrit <out>/<name>.bf16 : les poids déquantifiés (FP32, exactement ceux que lit llama.cpp) arrondis en BF16 (au plus proche,
pair — même arrondi que torch, vérifié), dans l'ordre C du tenseur GGUF. Aucun GPU, aucun réseau."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, "/workspace/work_v2/pydeps")


def work(t):
    import gguf
    from gguf import quants
    q = gguf.GGMLQuantizationType[t["qtype"]]; bs, ts = gguf.GGML_QUANT_SIZES[q]
    n = t["n"]; assert n % bs == 0 and n // bs * ts == t["nbytes"], (t["name"], n, bs, ts, t["nbytes"])
    mm = np.memmap(t["file"], mode="r", dtype=np.uint8, offset=t["offset"], shape=(t["nbytes"],))
    out = np.empty(n, dtype=np.uint16); step = (1 << 23) // bs * bs          # 8 M poids par morceau
    for a in range(0, n, step):
        b = min(n, a + step)
        x = quants.dequantize(np.asarray(mm[a // bs * ts: b // bs * ts]).reshape(1, -1), q).reshape(-1)
        u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        out[a:b] = ((u + (0x7FFF + ((u >> 16) & 1))) >> 16).astype(np.uint16)
    tmp = os.path.join(t["out"], t["name"] + ".tmp"); out.tofile(tmp); os.replace(tmp, os.path.join(t["out"], t["name"] + ".bf16"))
    return t["name"], n


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1])); os.makedirs(spec["out"], exist_ok=True)
    for t in spec["tasks"]: t["out"] = spec["out"]
    import multiprocessing as mp
    t0 = time.time(); tasks = sorted(spec["tasks"], key=lambda t: -t["n"]); tot = 0
    if tasks:
        with mp.Pool(min(spec.get("nproc", 64), len(tasks))) as pool:
            for name, n in pool.imap_unordered(work, tasks, chunksize=1): tot += n
    print("%d tenseurs, %.2f Md de poids en %.1fs" % (len(tasks), tot / 1e9, time.time() - t0))
