# Formic V2 — variante V1b_hc6 : connexions hyper en E8-LDLQ à +3 bits de plus que les autres familles fines (multiplicateur m/16, ~6 bpw).
# Recette T0 par ailleurs, calibration cal_w, à octets de cœur égaux à T0 (plan § 3, V3-alloc ; sensibilités : results/diag_T0.json).
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_w.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5, hc=0.0625)
spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True, extra=dict())
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("V1b_hc6 : multiplicateurs", {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()}, spec.get("expert_layer_scale") and "échelle par couche des experts")
out, per = C.run_variant("V1b_hc6", spec, X, model, tok, ple=ple, conf=True)
C.compare("V1b_hc6", "T0")
