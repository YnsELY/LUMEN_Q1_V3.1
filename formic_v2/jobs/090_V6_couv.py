# Formic V2 — variante V6-couv : recette T0, calibration doublée cal_w2 (1 280 documents × 2048), à octets de cœur égaux à T0 (plan § 3).
# Déclenchée parce que 6,4 % des experts sont sous le seuil n_min pour gate_up dans T0 (> 5 %).
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (E, Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_w2.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5)
spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True)
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("V6-couv : calibration", tuple(X.shape))
out, per = C.run_variant("V6_couv", spec, X, model, tok, ple=ple, conf=True)
C.compare("V6_couv", "T0")
