# Formic V2 — variante V3b_tot : experts par profondeur, couches précoces plus fines : couches 0-9 +0,4 bit, 10-19 +0,1, 20-29 -0,25, 30-39 -0,25 (direction qui limite le chaos des jetons lus).
# Recette T0 par ailleurs, calibration cal_w, à octets de cœur égaux à T0 (plan § 3, V3-alloc ; sensibilités : results/diag_T0.json).
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_w.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5)
spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True, extra=dict(expert_layer_scale={"0": 0.757858, "1": 0.757858, "2": 0.757858, "3": 0.757858, "4": 0.757858, "5": 0.757858, "6": 0.757858, "7": 0.757858, "8": 0.757858, "9": 0.757858, "10": 0.933033, "11": 0.933033, "12": 0.933033, "13": 0.933033, "14": 0.933033, "15": 0.933033, "16": 0.933033, "17": 0.933033, "18": 0.933033, "19": 0.933033, "20": 1.189207, "21": 1.189207, "22": 1.189207, "23": 1.189207, "24": 1.189207, "25": 1.189207, "26": 1.189207, "27": 1.189207, "28": 1.189207, "29": 1.189207, "30": 1.189207, "31": 1.189207, "32": 1.189207, "33": 1.189207, "34": 1.189207, "35": 1.189207, "36": 1.189207, "37": 1.189207, "38": 1.189207, "39": 1.189207}))
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("V3b_tot : multiplicateurs", {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()}, spec.get("expert_layer_scale") and "échelle par couche des experts")
out, per = C.run_variant("V3b_tot", spec, X, model, tok, ple=ple, conf=True)
C.compare("V3b_tot", "T0")
