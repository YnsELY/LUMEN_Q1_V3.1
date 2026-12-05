# Formic V2 — test de fumée de la passe (32 documents, couches 0 à 3, export, relecture, restauration). Nouveau fichier.
import os, sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q
importlib.reload(Q); Q.init(model); E.init(model, tok)
X = torch.load("/workspace/work_v2/data/cal_w.pt")[:32]
Q.rtn_curves()
spec = dict(mult=dict(experts=0.9, partage=0.45, deltanet=0.45, qsa=0.45, hc=0.3, embed=0.45, tete=0.45, indexeur=0.3, ple_proj=0.3), bs=16, nmin_factor=0.25)
info, cov = Q.run_pass("smoke", spec, X, stop_after=3)
print({k: round(v, 4) for k, v in info["ideal_bykind"].items()}, "réel E8 bpw %.4f idéal %.4f" % (info["real_bpw_e8"], info["ideal_bpw"]))
print(json.dumps(json.load(open(Q.PKG_ROOT + "/smoke.pass.json"))["times"], indent=0)[:1500])
ver = Q.verify_package(Q.PKG_ROOT + "/smoke"); print(ver)
t = time.time(); Q.restore_teacher(); print("restauration %.0fs" % (time.time() - t))
r, per = E.report("apres_restauration", "dev", rows=list(range(0, 120, 9)), save=False)
