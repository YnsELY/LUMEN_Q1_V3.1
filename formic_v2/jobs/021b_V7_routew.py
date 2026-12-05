# Formic V2 — variante V7-routew : Gram des experts pondéré par (poids de routage)² (l'erreur d'un expert n'atteint la sortie que multipliée
# par son poids de routage ; variante V3 du mandat V1.5, restée non testée). Recette T0 par ailleurs, calibration cal_B, octets de cœur égaux.
# Référence : V2b_calB (même calibration, Gram non pondéré).
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (E, Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_B.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5)
spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True, extra=dict(route_w=True))
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("V7-routew : calibration", tuple(X.shape), "; Gram des experts pondéré par le poids de routage")
out, per = C.run_variant("V7_routew", spec, X, model, tok, ple=ple, conf=True)
C.compare("V7_routew", "V2b_calB"); C.compare("V7_routew", "T0")
