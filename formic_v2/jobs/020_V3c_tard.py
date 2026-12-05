# Formic V2 — variante V3c_tard : experts par profondeur, couches tardives plus fines : couches 0-9 -0,4 bit, 10-19 -0,1, 20-29 +0,25, 30-39 +0,25 (direction optimale pour le texte brut d'après les sensibilités isolées).
# Recette T0 par ailleurs, calibration cal_w, à octets de cœur égaux à T0 (plan § 3, V3-alloc ; sensibilités : results/diag_T0.json).
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_w.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5)
spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True, extra=dict(expert_layer_scale={"0": 1.319508, "1": 1.319508, "2": 1.319508, "3": 1.319508, "4": 1.319508, "5": 1.319508, "6": 1.319508, "7": 1.319508, "8": 1.319508, "9": 1.319508, "10": 1.071773, "11": 1.071773, "12": 1.071773, "13": 1.071773, "14": 1.071773, "15": 1.071773, "16": 1.071773, "17": 1.071773, "18": 1.071773, "19": 1.071773, "20": 0.840896, "21": 0.840896, "22": 0.840896, "23": 0.840896, "24": 0.840896, "25": 0.840896, "26": 0.840896, "27": 0.840896, "28": 0.840896, "29": 0.840896, "30": 0.840896, "31": 0.840896, "32": 0.840896, "33": 0.840896, "34": 0.840896, "35": 0.840896, "36": 0.840896, "37": 0.840896, "38": 0.840896, "39": 0.840896}))
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("V3c_tard : multiplicateurs", {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()}, spec.get("expert_layer_scale") and "échelle par couche des experts")
out, per = C.run_variant("V3c_tard", spec, X, model, tok, ple=ple, conf=True)
C.compare("V3c_tard", "T0")
