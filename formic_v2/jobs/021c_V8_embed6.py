# Formic V2 — variante V8_embed6 : `embed` à +3 bits de plus (multiplicateur m/16, ~6 bpw) : seul à 3,15 bpw il ajoute 0,11 de KL agentique au plancher, à ~6 bits il n'ajoute rien ; il ne coûte rien en vitesse (une ligne lue par jeton).
# Recette T0 par ailleurs, calibration cal_w, à octets de cœur égaux (budget commun des variantes). Sensibilités : results/diag_T0.json, results/diag_sensibilite_lue.json.
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (E, Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_w.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.0625, tete=0.5)
spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True)
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("V8_embed6 : multiplicateurs", {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()})
out, per = C.run_variant("V8_embed6", spec, X, model, tok, ple=ple, conf=True)
C.compare("V8_embed6", "T0")
