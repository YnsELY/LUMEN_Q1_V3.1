# Formic V2 — variante V4-spec : lignes des jetons de contrôle (identifiants >= 248044) et des noms de rôle de `embed` et de la tête au pas / 4
# (+2 bits sur ~280 lignes, < 1 Mo), recette T0 par ailleurs, à octets de cœur égaux à T0 (plan § 3 ; hypothèse H2 de V1.5).
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.restore_teacher(); P.uninstall(); Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_w.pt")
ids = list(range(248044, 248320))
for w in ("system", "user", "assistant", "tool"):
    t = tok.encode(w, allow_special_tokens=False)
    if len(t) == 1: ids.append(t[0])
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5)
spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True, extra=dict(fine_rows=dict(ids=ids, factor=4.0)))
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"])
print("V4-spec :", len(ids), "lignes fines ; multiplicateurs", {k: (round(v, 6) if v else None) for k, v in spec["mult"].items()})
out, per = C.run_variant("V4_spec", spec, X, model, tok, ple=ple, conf=True)
C.compare("V4_spec", "T0")
