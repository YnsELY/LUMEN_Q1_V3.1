# Formic V2 — variante V2c-calC : recette T0, calibration cal_C (cal_B + 160 documents de trajectoires SWE-smith de plus), à octets de cœur égaux à T0 (plan § 3).
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_C.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5)
spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True)
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("V2c-calC : calibration", tuple(X.shape), "; multiplicateurs", {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()})
out, per = C.run_variant("V2c_calC", spec, X, model, tok, ple=ple, conf=True)
C.compare("V2c_calC", "T0")
C.compare("V2c_calC", "V2_cal")
