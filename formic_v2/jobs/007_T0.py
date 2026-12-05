# Formic V2 — témoin T0 : F1 + V4 transposée (mandat § 6.1), cœur visé 11,0 Go, table PLE à 4 bits (règle choisie par le job 006).
# Dérivé de formic_inkling/jobs/006_L0.py et 011_V4.py.
import os, sys, json, time, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (E, Q, P, q4_agent, TC, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES
for part in ("dev", "conf"):
    if part not in E.S.get("pq", {}): E.load_protocol(part); E.teacher_cache(part)
Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
X = torch.load("/workspace/work_v2/data/cal_w.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5)        # V4 : tout sauf les experts routés à +1 bit
spec = C.make_spec(model, 11.0e9, rel)
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("T0 : multiplicateurs", {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()}, "; PLE", ple, "; calibration", tuple(X.shape))
out, per = C.run_variant("T0", spec, X, model, tok, ple=ple, conf=True, toolcalls=True, keep_stu=True)
json.dump(dict(ratios=C.ratios_from_pass("T0"), core_bytes_real=out["info"]["core_bytes_real"]), open(RES + "/budget_reference.json", "w"), indent=1)
print("rapports LDLQ / au plus proche par famille :", {k: round(v, 5) for k, v in C.ratios_from_pass("T0").items()})
