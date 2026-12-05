TAG = 'IsValorum_APEX-MiniPlus-V3'; FILES = ['/workspace/work_v2/gguf/IsValorum/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-00001-of-00002.gguf', '/workspace/work_v2/gguf/IsValorum/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-00002-of-00002.gguf']; TOOLCALLS = True
# Formic V2 — mesure d'un GGUF concurrent sur le protocole P-Q (sélection + confirmation), dans le graphe du professeur.
# Gabarit instancié par jobs/111_make_gguf_jobs.py (TAG, FILES). Voir lab/gguf_load.py pour la méthode et ses limites.
import os, sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_campaign as C, gguf_load as G
for m in (E, Q, P, G): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES
G.restore_ple(model); Q.restore_teacher(); P.uninstall()
t0 = time.time()
try:
    info = G.load(model, FILES, TAG)
    json.dump(info, open(RES + f"/gguf_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    r, per = E.report(TAG, "dev", info=dict(gguf=TAG, core_bytes_real=info["core_bytes"], text_bytes_real=info["text_bytes"], ple_bytes=info["ple_bytes"]))
    print("      domaines (sélection) : " + " ".join("%s:%.4f" % (k[:6], x["kl"]) for k, x in r["by_domain"].items()))
    E.report(TAG, "conf", info=dict(gguf=TAG))
    if TOOLCALLS:
        import q4_toolcalls as TC
        tasks = [json.loads(l) for l in open("/workspace/work_v2/data/toolcall_tasks.jsonl")]; ref = json.load(open(f"{RES}/toolcalls_BF16.json"))["results"]
        res = TC.run(model, tok, tasks); sc = TC.score(res, tasks, ref)
        json.dump(dict(score=sc, results=res), open(f"{RES}/toolcalls_{TAG}.json", "w"), ensure_ascii=False, indent=0)
        print(f"[{TAG}] appels d'outil : " + str({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sc.items() if k != "counts"}))
finally:
    G.restore_ple(model); Q.restore_teacher()
print(f"[{TAG}] GGUF mesuré en {time.time() - t0:.0f}s")
