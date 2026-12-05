# Formic V2 — variantes V5-pond : Gram pondéré par jeton dans les documents étiquetés de cal_B (plan § 3), recette T0 par ailleurs.
#   V5a : jetons écrits par le modèle (texte, raisonnement, appels d'outil) × 3 ; V5b : réponses d'outil × 3. Référence : V2b_calB (même calibration, sans pondération).
import os, sys, json, importlib, torch
sys.path.insert(0, "/workspace/LUMEN_Q1_V3.1/formic_v2/lab")
import q4_eval as E, q4_quant as Q, q4_ple as P, q4_toolcalls as TC, q4_agent, q4_campaign as C
for m in (E, Q, P, C): importlib.reload(m)
E.init(model, tok); Q.init(model); RES = C.RES; Q.rtn_curves()
ref = json.load(open(RES + "/budget_reference.json")); X = torch.load("/workspace/work_v2/data/cal_B.pt"); L = torch.load("/workspace/work_v2/data/cal_B_lab.pt")
rel = dict(experts=1.0, partage=0.5, deltanet=0.5, qsa=0.5, embed=0.5, tete=0.5)
ple = tuple(json.load(open(RES + "/ple_choice.json"))["ple"]); lab = L["lab"].long(); known = L["known"][:, None].expand_as(lab)
for vid, segs in (("V5a_pond_ecrits", (1, 2, 3)), ("V5b_pond_outils", (6,))):
    if os.environ.get("V5_ONLY") and os.environ["V5_ONLY"] != vid: continue
    w = torch.ones(lab.shape, dtype=torch.float32)
    for s_ in segs: w[(lab == s_) & known] = 3.0
    spec = C.make_spec(model, ref["core_bytes_real"], rel, ratio=ref["ratios"], absorb=True, extra=dict(tokw_desc=dict(segments=list(segs), weight=3.0, weighted_tokens=int((w > 1).sum()))))
    print(vid, ": jetons pondérés", int((w > 1).sum()), "sur", w.numel())
    out, per = C.run_variant(vid, spec, X, model, tok, ple=ple, conf=True, tokw=w)
    C.compare(vid, "V2b_calB"); C.compare(vid, "T0")
